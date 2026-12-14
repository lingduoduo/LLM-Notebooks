from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from heapq import nlargest

from judge import Judge
from tree import Node

SEPARATE_WORKERS = 8  # per-unit calls in flight in separate mode


@dataclass(frozen=True)
class NavigationConfig:
    keep_threshold: float = 0.3
    k: int = 4
    floor: float = 0.1
    tag_threshold: float = 0.5
    r: int | None = None
    m: int = 20
    use_choice: bool = True
    binary_question: str = "Is Candidate {n} relevant to the query?"
    choice_question: str = "Which candidate is most relevant to the query?"
    returnable: Callable[[Node], bool] = lambda n: n.is_leaf

    level_k: tuple[int, ...] = ()
    # Opt-in recovery from irreversible pruning: if the best returnable score after
    # descent is below `recover_below`, re-open the `recover` highest-scoring pruned
    # branches once. 0 keeps the paper's strict never-expand-pruned behaviour.
    recover: int = 0
    recover_below: float = 0.5
    # None: any eligible child hides its parent (most specific wins). A number m: a
    # child hides its parent only if it scores within m of it, and a child scoring
    # more than m below an eligible returnable parent is treated as inherited.
    specificity_margin: float | None = None

    def __post_init__(self):
        if self.k < 1 or any(k < 1 for k in self.level_k):
            raise ValueError("branch budgets must be positive")
        if self.r is not None and self.r < 0:
            raise ValueError("result budget r must be nonnegative")
        if self.m < 0:
            raise ValueError("choice shortlist size m must be nonnegative")
        if self.recover < 0:
            raise ValueError("recovery budget must be nonnegative")
        if self.specificity_margin is not None and self.specificity_margin < 0:
            raise ValueError("specificity_margin must be nonnegative")


def retrieval_config(**overrides) -> NavigationConfig:
    """Top-k branches -> global top-r passages -> optional head-only choice.

    Passage retrieval uses ranking, rather than taxonomy tagging thresholds.
    """
    options = {"keep_threshold": 0.0, "floor": 0.0, "tag_threshold": 0.0,
               "r": 10, "m": 5}
    options.update(overrides)
    return NavigationConfig(**options)


@dataclass
class Ranked:
    id: str
    p_bin: float | None
    p_mul: float | None = None
    source: str = "inferred"


@dataclass
class Result:
    ranked: list[Ranked]
    trace: list[dict]
    latency_s: float


class _Stage:
    """Times one stage and counts its judge requests."""

    def __init__(self, judge):
        self.judge = judge
        self.calls = 0

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.r0 = getattr(self.judge, "requests", None)
        return self

    def call(self, method: str, *args):
        self.calls += 1
        return getattr(self.judge, method)(*args)

    def __exit__(self, *exc):
        self.latency_s = time.perf_counter() - self.t0
        r1 = getattr(self.judge, "requests", None)
        if isinstance(self.r0, int) and isinstance(r1, int):
            self.requests = r1 - self.r0
        else:
            self.requests = self.calls

    def record(self, entry: dict) -> dict:
        return {**entry, "latency_s": self.latency_s, "requests": self.requests}


def navigate(root: Node, query: str, judge: Judge, config: NavigationConfig) -> Result:
    t0 = time.perf_counter()
    nodes: dict[str, Node] = {}
    scores: dict[str, float] = {}
    trace: list[dict] = []
    pruned: dict[str, int] = {}  # pruned internal node id -> its level
    _descend(list(root.children), 0, query, judge, config, nodes, scores, trace, pruned)
    if config.recover:
        _recover(query, judge, config, nodes, scores, trace, pruned)
    units = [n for n in nodes.values() if config.returnable(n)]
    ranked = _tag_and_choose(units, scores, query, judge, config, trace)
    return Result(ranked, trace, time.perf_counter() - t0)


def _recover(query, judge, config, nodes, scores, trace, pruned) -> None:
    best = max((scores[n.id] for n in nodes.values() if config.returnable(n)), default=None)
    if best is not None and best >= config.recover_below:
        return
    reopen = nlargest(config.recover, pruned, key=lambda i: scores[i])  # ties: pruning order
    if not reopen:
        return
    trace.append({"judgment": "recovery", "best_returnable": best,
                  "threshold": config.recover_below, "reopened": reopen,
                  "latency_s": 0.0, "requests": 0})
    levels = {node_id: pruned.pop(node_id) for node_id in reopen}
    # Branches from one level are expanded together, keeping that level's budgets below.
    for level in sorted(set(levels.values())):
        children = [c for i in reopen if levels[i] == level for c in nodes[i].children]
        _descend(children, level + 1, query, judge, config, nodes, scores, trace, {},
                 recovery=True)


def _descend(candidates, level, query, judge, config, nodes, scores, trace, pruned,
             *, recovery: bool = False) -> None:
    while candidates:
        budget = config.level_k[level] if level < len(config.level_k) else config.k
        with _Stage(judge) as st:
            p = st.call("binary", query, candidates, config.binary_question)
        scores.update(p)
        nodes.update({c.id: c for c in candidates})
        internal = [c for c in candidates if not c.is_leaf]
        keep = nlargest(budget, (c for c in internal if p[c.id] >= config.keep_threshold),
                        key=lambda c: p[c.id])
        if not keep and internal:
            best = max(internal, key=lambda c: p[c.id])
            if p[best.id] >= config.floor:
                keep = [best]
        kept_ids = {c.id for c in keep}
        dropped = [c.id for c in internal if c.id not in kept_ids]
        pruned.update((i, level) for i in dropped)
        entry = {
            "level": level, "budget": budget, "judgment": "parallel_binary",
            "judged": [c.id for c in candidates],
            "p": dict(p),
            "kept": [c.id for c in keep],
            "pruned": dropped,
        }
        if recovery:
            entry["recovery"] = True
        trace.append(st.record(entry))
        candidates = [child for c in keep for child in c.children]
        level += 1


def score_units(units: Sequence[Node], query: str, judge: Judge, config: NavigationConfig,
                *, separate: bool = False) -> Result:
    t0 = time.perf_counter()
    trace: list[dict] = []
    scores: dict[str, float] = {}
    with _Stage(judge) as st:
        if separate:
            with ThreadPoolExecutor(max_workers=SEPARATE_WORKERS) as pool:
                parts = list(pool.map(
                    lambda u: judge.binary(query, [u], config.binary_question), units))
            st.calls += len(parts)
            for part in parts:  # map keeps unit order, so scores match the sequential run
                scores.update(part)
        else:
            scores.update(st.call("binary", query, list(units), config.binary_question))
    trace.append(st.record({"judgment": "independent_binary" if separate else "parallel_binary",
                            "judged": [u.id for u in units], "p": dict(scores),
                            "kept": [], "pruned": []}))
    ranked = _tag_and_choose(list(units), scores, query, judge, config, trace)
    return Result(ranked, trace, time.perf_counter() - t0)


def eligible_units(units: Sequence[Node], scores: dict[str, float], threshold: float,
                   margin: float | None = None) -> list[Node]:
    """Units to report, in input order, under the parent/child specificity rule."""
    parent = {c.id: u for u in units for c in u.children}
    result = []
    for u in units:
        s = scores[u.id]
        if s < threshold:
            continue
        kids = [scores[c.id] for c in u.children if c.id in scores and scores[c.id] >= threshold]
        if margin is None:
            if kids:
                continue
        else:
            if any(k >= s - margin for k in kids):
                continue
            p = parent.get(u.id)
            if p is not None and scores.get(p.id, 0.0) >= threshold and s < scores[p.id] - margin:
                continue
        result.append(u)
    return result


def _tag_and_choose(units: list[Node], scores: dict[str, float], query: str, judge: Judge,
                    config: NavigationConfig, trace: list[dict]) -> list[Ranked]:
    eligible = eligible_units(units, scores, config.tag_threshold, config.specificity_margin)
    # Both paths preserve judged order on ties. A bounded result needs only O(r) space.
    tags = (sorted(eligible, key=lambda u: scores[u.id], reverse=True) if config.r is None
            else nlargest(config.r, eligible, key=lambda u: scores[u.id]))
    ranked = [Ranked(u.id, scores[u.id]) for u in tags]
    if config.use_choice and min(len(tags), config.m) >= 2:
        short = tags[: config.m]
        with _Stage(judge) as st:
            q = st.call("choice", query, short, config.choice_question)
        p_mul = {u.id: q.get(u.id, 0.0) for u in short}
        head = sorted(ranked[: len(short)], key=lambda x: -p_mul[x.id])
        for x in head:
            x.p_mul = p_mul[x.id]
        ranked = head + ranked[len(short):]
        trace.append(st.record({"judgment": "multiple_choice",
                                "choice": [u.id for u in short], "p": p_mul}))
    return ranked
