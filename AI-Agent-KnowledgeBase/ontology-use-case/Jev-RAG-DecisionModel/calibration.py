"""Fit post-navigation thresholds from an evaluation report, offline.

The tag threshold and parent/child specificity margin act only after the tree
has been navigated: they choose which already-judged units to report. Changing
them never changes which nodes the decision model judges, so they can be refit
from the P(Yes) scores recorded in an `eval` report's traces with no API calls.

Every fit reports leave-one-out cross-validation: for each room the settings are
chosen on the other rooms and scored on the held-out one. That estimate, not the
in-sample score, is what to expect on new rooms, and it is still drawn from the
same benchmark; validate on new labeled data before relying on it.
"""
from __future__ import annotations

import datetime
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from navigate import eligible_units
from tree import Node, walk

THRESHOLDS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
MARGINS = (None, 0.1, 0.2, 0.3)
DEFAULT = (0.5, None)
FORMAT_VERSION = 1


@dataclass(frozen=True)
class Room:
    case_id: str
    scores: dict[str, float]
    gold: frozenset[str]
    declared: frozenset[str] = frozenset()


def scores_from_trace(trace: Sequence[dict]) -> dict[str, float]:
    """Binary P(Yes) for every unit the run judged (choice stages excluded)."""
    scores: dict[str, float] = {}
    for stage in trace:
        if "choice" in stage or "reopened" in stage:
            continue
        scores.update(stage.get("p", {}))
    return scores


def rooms_from_report(report: dict, run_name: str, cases: Sequence[dict]) -> list[Room]:
    runs = report["runs"] if isinstance(report, dict) else report
    run = next((r for r in runs if r["name"] == run_name), None)
    if run is None:
        raise ValueError(f"run {run_name!r} not in report; have: {[r['name'] for r in runs]}")
    if not run.get("rows"):
        raise ValueError(f"run {run_name!r} has no per-case rows to calibrate from")
    by_id = {c["id"]: c for c in cases}
    rooms = []
    for row in run["rows"]:
        case = by_id[row["case_id"]]
        rooms.append(Room(row["case_id"], scores_from_trace(row.get("trace") or []),
                          frozenset(case["expected_concepts"]),
                          frozenset(case.get("self_declared_concepts", ()))))
    return rooms


class Calibrator:
    def __init__(self, root: Node, returnable: Callable[[Node], bool]):
        self.units = [n for n in walk(root) if returnable(n)]

    def predict(self, room: Room, threshold: float, margin: float | None) -> set[str]:
        units = [u for u in self.units if u.id in room.scores]
        return {u.id for u in eligible_units(units, room.scores, threshold, margin)} | room.declared

    def counts(self, rooms: Sequence[Room], setting) -> tuple[int, int, int]:
        tp = fp = fn = 0
        for room in rooms:
            predicted = self.predict(room, *setting)
            tp += len(predicted & room.gold)
            fp += len(predicted - room.gold)
            fn += len(room.gold - predicted)
        return tp, fp, fn

    def best(self, rooms: Sequence[Room], grid) -> tuple:
        # Ties go to the default, then to the lower threshold and the stricter rule.
        return max(grid, key=lambda g: (micro_f1(self.counts(rooms, g)), g == DEFAULT,
                                        -g[0], g[1] is None, -(g[1] or 0)))

    def fit(self, rooms: Sequence[Room], thresholds=THRESHOLDS, margins=MARGINS) -> dict:
        if len(rooms) < 2:
            raise ValueError("calibration needs at least two rooms")
        grid = [(t, m) for t in thresholds for m in margins]
        if DEFAULT not in grid:
            grid.append(DEFAULT)
        chosen = self.best(rooms, grid)
        held_out = [0, 0, 0]
        picks: Counter = Counter()
        for i in range(len(rooms)):
            setting = self.best(rooms[:i] + rooms[i + 1:], grid)
            picks[setting] += 1
            for j, value in enumerate(self.counts([rooms[i]], setting)):
                held_out[j] += value
        return {
            "tag_threshold": chosen[0],
            "specificity_margin": chosen[1],
            "rooms": len(rooms),
            "default": _summary(self.counts(rooms, DEFAULT)),
            "in_sample": _summary(self.counts(rooms, chosen)),
            "leave_one_out": _summary(tuple(held_out)),
            "fold_choices": [{"tag_threshold": t, "specificity_margin": m, "folds": n}
                             for (t, m), n in picks.most_common()],
            "grid": {"thresholds": list(thresholds), "margins": list(margins)},
        }


def micro_f1(counts) -> float:
    tp, fp, fn = counts
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def _summary(counts) -> dict:
    tp, fp, fn = counts
    return {"tp": tp, "fp": fp, "fn": fn, "micro_f1": round(micro_f1(counts), 4)}


def write_calibration(result: dict, path: Path, *, source: str, run: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": FORMAT_VERSION, "source_report": source, "run": run,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            **result}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_calibration(path: Path) -> dict:
    """NavigationConfig overrides from a calibration file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != FORMAT_VERSION:
        raise ValueError(f"unsupported calibration file version: {data.get('version')!r}")
    threshold, margin = data["tag_threshold"], data["specificity_margin"]
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("calibration tag_threshold must be in [0, 1]")
    if margin is not None and (not isinstance(margin, (int, float)) or margin < 0):
        raise ValueError("calibration specificity_margin must be null or nonnegative")
    return {"tag_threshold": float(threshold),
            "specificity_margin": None if margin is None else float(margin)}
