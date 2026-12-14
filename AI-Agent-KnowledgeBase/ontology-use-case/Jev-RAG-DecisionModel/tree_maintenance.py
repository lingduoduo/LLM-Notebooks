"""Incremental maintenance of an auto-built keyword tree.

Applies a corpus diff to an existing tree instead of re-clustering everything:
removed keywords are deleted, new keywords are routed to the nearest existing
cluster by embedding centroid (an offline build step, never a query-time
search), clusters that grow past the split limit are re-split locally, and only
clusters whose membership changed are described again. A new keyword farther
from its nearest centroid than almost every existing member is from its own
(the `novelty_quantile` of member-to-centroid distances) is treated as novel;
enough novel keywords form new top-level clusters. Accumulated churn is tracked so the caller knows when
a full rebuild is due.
"""
from __future__ import annotations

import copy
import math
import re
from collections import defaultdict, deque
from collections.abc import Callable

from tree_build_cache import TreeBuildCache, validate_vectors
from tree_builder import cluster_groups, describe_members
from tree_quality import audit_keyword_tree

DEFAULT_NOVELTY_QUANTILE = 0.99
DEFAULT_REBUILD_CHURN = 0.3


def _numeric_suffix(node_id: str, prefix: str) -> int | None:
    match = re.fullmatch(re.escape(prefix) + r"(\d+)", node_id or "")
    return int(match.group(1)) if match else None


def _centroid(idx: list[int], vectors) -> list[float]:
    dim = len(vectors[idx[0]])
    return [sum(vectors[i][d] for i in idx) / len(idx) for d in range(dim)]


def _dist(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))] if ordered else 0.0


class _Group:
    """An internal node whose children are leaves: (leaf_id, row index) pairs."""

    def __init__(self, node: dict, members: list[tuple[str, int]], before: list[str]):
        self.node, self.id, self.members, self.before = node, node["id"], members, before
        self.centroid: list[float] = []
        self.size_before = 0


def update_keyword_tree(old: dict, rows: list[dict], embed: Callable, kmeans: Callable,
                        describe: Callable, *, cache: TreeBuildCache | None = None,
                        csv_sha256: str | None = None,
                        novelty_quantile: float = DEFAULT_NOVELTY_QUANTILE,
                        rebuild_churn: float = DEFAULT_REBUILD_CHURN) -> dict:
    """Return a new tree with `rows` applied to `old`; `old` is not modified."""
    if not 0 < novelty_quantile <= 1 or rebuild_churn <= 0:
        raise ValueError("novelty_quantile must be in (0, 1] and rebuild_churn positive")
    audit = audit_keyword_tree(old)
    if any(issue["severity"] == "error" for issue in audit["issues"]):
        raise ValueError("existing tree has structural errors; run audit-tree or rebuild")
    meta = copy.deepcopy(old.get("meta", {}))
    leaf_size, split_over, seed = meta.get("leaf_size", 5), meta.get("split_over", 8), meta.get("seed", 0)
    cache_before = dict(cache.stats) if cache else {}

    keywords = [r["keyword"] for r in rows]
    vectors = []
    if keywords:
        vectors = (cache.embed(keywords, embed) if cache
                   else validate_vectors(embed(keywords), len(keywords)))
    available: dict[str, deque[int]] = defaultdict(deque)
    for i, kw in enumerate(keywords):
        available[kw].append(i)

    # 1. Match old leaves to current rows by keyword text; leaf ids stay durable.
    old_leaf_count, removed, concept_changes, max_leaf = 0, 0, 0, -1
    tops: list[dict] = []
    for top in old["tree"].get("children", []):
        entry = {"node": top, "groups": [], "direct": False}
        children = top.get("children", [])
        if children and all("keyword" in c for c in children):
            entry["direct"] = True
            parents = [(top, children)]
        else:
            parents = [(sub, sub.get("children", [])) for sub in children]
        for parent, leaves in parents:
            members = []
            for leaf in leaves:
                old_leaf_count += 1
                suffix = _numeric_suffix(leaf["id"], "kw")
                max_leaf = max(max_leaf, suffix if suffix is not None else -1)
                if available[leaf["keyword"]]:
                    i = available[leaf["keyword"]].popleft()
                    concept_changes += rows[i]["concept_id"] != leaf.get("concept_id", "")
                    members.append((leaf["id"], i))
                else:
                    removed += 1
            entry["groups"].append(
                _Group(parent, members, sorted(leaf["keyword"] for leaf in leaves)))
        entry["before"] = sorted(kw for g in entry["groups"] for kw in g.before)
        tops.append(entry)
    added = sorted(i for queue in available.values() for i in queue)
    next_leaf = max_leaf + 1
    new_ids = {}
    for i in added:
        new_ids[i] = f"kw{next_leaf:03d}"
        next_leaf += 1

    # 2. Route each new keyword with centroids frozen from surviving members.
    for entry in tops:
        entry["groups"] = [g for g in entry["groups"] if g.members]
    live = [e for e in tops if e["groups"]]
    spread = []
    for entry in live:
        idx = [i for g in entry["groups"] for _, i in g.members]
        entry["centroid"] = _centroid(idx, vectors)
        entry["size_before"] = len(idx)
        spread += [_dist(vectors[i], entry["centroid"]) for i in idx]
        for g in entry["groups"]:
            g.centroid = _centroid([i for _, i in g.members], vectors)
            g.size_before = len(g.members)
    # Global, not per-cluster: a single cluster's radius is too noisy a bound.
    reach = _quantile(spread, novelty_quantile)
    novel, forced = [], 0
    for i in added:
        if not live:
            novel.append(i)
            continue
        entry = min(live, key=lambda e: _dist(vectors[i], e["centroid"]))
        if reach > 0 and _dist(vectors[i], entry["centroid"]) > reach:
            novel.append(i)
            continue
        group = min(entry["groups"], key=lambda g: _dist(vectors[i], g.centroid))
        group.members.append((new_ids[i], i))
    novel_clusters = []
    if novel and (len(novel) >= leaf_size or not live):
        sizes = [sum(len(g.members) for g in e["groups"]) for e in live]
        mean_size = sum(sizes) / len(sizes) if sizes else len(novel)
        k = max(1, round(len(novel) / max(mean_size, 1)))
        novel_clusters = cluster_groups(novel, vectors, kmeans, k, seed)
    elif novel:  # too few to form a cluster: attach to the nearest one, but report it
        for i in novel:
            entry = min(live, key=lambda e: _dist(vectors[i], e["centroid"]))
            group = min(entry["groups"], key=lambda g: _dist(vectors[i], g.centroid))
            group.members.append((new_ids[i], i))
            forced += 1

    # 3. Rebuild the node dicts; describe only changed (or previously fallback) clusters.
    stats = {"redescribed": 0, "retried_fallbacks": 0, "resplit": 0, "fallback_descriptions": 0}

    def leaf(leaf_id: str, i: int) -> dict:
        return {"id": leaf_id, "keyword": keywords[i], "concept_id": rows[i]["concept_id"]}

    def labelled(node_id: str, members, previous: dict | None, before: list[str], children):
        idx = [i for _, i in members]
        same = previous is not None and before == sorted(keywords[i] for i in idx)
        if same and previous.get("description_source") != "fallback":
            label = {key: previous[key] for key in
                     ("description", "representative_keywords", "description_source")
                     if key in previous}
        else:
            label = describe_members(idx, keywords, vectors, describe, cache)
            stats["retried_fallbacks" if same else "redescribed"] += 1
        stats["fallback_descriptions"] += label.get("description_source") == "fallback"
        return {"id": node_id, **label, "children": children}

    def split(node_id: str, members) -> list[dict]:
        idx = [i for _, i in members]
        ids = dict((i, leaf_id) for leaf_id, i in members)
        groups = cluster_groups(idx, vectors, kmeans, math.ceil(len(idx) / leaf_size), seed)
        return [labelled(f"{node_id}.{j}", [(ids[i], i) for i in g], None, [],
                         [leaf(ids[i], i) for i in g]) for j, g in enumerate(groups)]

    new_top, subclusters = [], 0
    for entry in live:
        members = [m for g in entry["groups"] for m in g.members]
        # Only growth triggers a split; k-means may have left oversized groups at build time.
        overflow = (len(members) > max(split_over, entry["size_before"]) if entry["direct"]
                    else any(len(g.members) > max(split_over, g.size_before)
                             for g in entry["groups"]))
        if overflow:
            children = split(entry["node"]["id"], members)
            stats["resplit"] += 1
        elif entry["direct"]:
            children = [leaf(leaf_id, i) for leaf_id, i in members]
        else:
            children = [labelled(g.id, g.members, g.node, g.before,
                                 [leaf(leaf_id, i) for leaf_id, i in g.members])
                        for g in entry["groups"]]
        subclusters += sum("keyword" not in c for c in children)
        new_top.append(labelled(entry["node"]["id"], members, entry["node"],
                                entry["before"], children))
    next_top = 1 + max([_numeric_suffix(t["id"], "c") or 0 for t in old["tree"].get("children", [])]
                       or [-1])
    for g in novel_clusters:
        node_id = f"c{next_top}"
        next_top += 1
        members = [(new_ids[i], i) for i in g]
        if len(g) > split_over:
            children = split(node_id, members)
            subclusters += len(children)
        else:
            children = [leaf(leaf_id, i) for leaf_id, i in members]
        new_top.append(labelled(node_id, members, None, [], children))

    # 4. Metadata: diff, churn since the last full build, rebuild advice.
    previous = meta.get("maintenance", {})
    base = previous.get("base_leaf_count", old_leaf_count) or 1
    churn = previous.get("churn_since_build", 0.0) + (len(added) + removed) / base
    reasons = []
    if churn >= rebuild_churn:
        reasons.append(f"churn since full build {churn:.2f} >= {rebuild_churn}")
    configured = meta.get("clusters", 20)
    if len(new_top) > 2 * configured:
        reasons.append(f"{len(new_top)} top-level clusters > 2 x configured {configured}")
    meta["counts"] = {"keywords": len(rows), "clusters": len(new_top), "subclusters": subclusters,
                      "fallback_descriptions": stats["fallback_descriptions"]}
    meta["keywords_sha256"] = csv_sha256
    meta["build_cache"] = {
        "enabled": cache is not None,
        **({key: count - cache_before[key] for key, count in cache.stats.items()} if cache else {}),
    }
    meta["maintenance"] = {
        "updates": previous.get("updates", 0) + 1,
        "base_leaf_count": base,
        "churn_since_build": round(churn, 6),
        "rebuild_recommended": bool(reasons),
        "rebuild_reasons": reasons,
        "novelty_quantile": novelty_quantile,
        "novelty_distance": round(reach, 6),
        "last_update": {
            "added": len(added), "removed": removed, "concept_changes": concept_changes,
            "routed": len(added) - len(novel) + forced,
            "new_clusters": len(novel_clusters), "forced_outliers": forced,
            "resplit_clusters": stats["resplit"],
            "removed_clusters": len(tops) - len(live),
            "redescribed": stats["redescribed"],
            "retried_fallbacks": stats["retried_fallbacks"],
        },
    }
    result = {"meta": meta,
              "tree": {**{k: v for k, v in old["tree"].items() if k != "children"},
                       "children": new_top}}
    meta["quality"] = audit_keyword_tree(result)
    return result
