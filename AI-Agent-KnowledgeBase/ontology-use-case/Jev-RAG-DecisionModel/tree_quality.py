"""Mechanical tree diagnostics, not a semantic relevance or summary-quality score."""
from __future__ import annotations

GENERIC_DESCRIPTIONS = {"all documents", "various documents", "miscellaneous", "other",
                        "general information", "all keywords", "各类文档", "其他"}


def audit_keyword_tree(data: dict) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("tree"), dict):
        raise ValueError("expected a keyword tree object with a tree root")
    meta = data.get("meta", {})
    if not isinstance(meta, dict):
        raise ValueError("tree metadata must be an object")
    limit = meta.get("split_over", 64)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("split_over must be a positive integer")
    issues, ids = [], set()
    counts = {"leaf_count": 0, "internal_nodes": 0, "max_depth": 0, "max_children": 0}
    pending = [(data["tree"], 0)]
    while pending:
        node, depth = pending.pop()
        if not isinstance(node, dict):
            raise ValueError("tree nodes must be objects")
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id or node_id in ids:
            issues.append({"node_id": node_id, "code": "invalid_or_duplicate_id", "severity": "error"})
        if isinstance(node_id, str):
            ids.add(node_id)
        counts["max_depth"] = max(counts["max_depth"], depth)
        if "keyword" in node:
            counts["leaf_count"] += 1
            continue
        children = node.get("children", [])
        if not isinstance(children, list):
            raise ValueError("internal children must be a list")
        counts["internal_nodes"] += 1
        counts["max_children"] = max(counts["max_children"], len(children))
        if depth:  # the root's catch-all label is not used for routing
            description = node.get("description")
            if not isinstance(description, str) or not description.strip():
                issues.append({"node_id": node_id, "code": "empty_description", "severity": "warning"})
            elif description.casefold().strip(" .!?，。！？\n\t") in GENERIC_DESCRIPTIONS:
                issues.append({"node_id": node_id, "code": "generic_description", "severity": "warning"})
            if node.get("description_source") == "fallback":
                issues.append({"node_id": node_id, "code": "fallback_description", "severity": "warning"})
            if len(children) > limit:
                issues.append({"node_id": node_id, "code": "wide_branch", "severity": "warning"})
            if not children:
                issues.append({"node_id": node_id, "code": "empty_branch", "severity": "error"})
        pending.extend((child, depth + 1) for child in reversed(children))
    return {**counts, "semantic_quality_evaluated": False, "issues": issues}
