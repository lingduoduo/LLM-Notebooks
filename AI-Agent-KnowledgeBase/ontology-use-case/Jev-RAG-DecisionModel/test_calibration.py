import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from calibration import (Calibrator, Room, load_calibration, rooms_from_report,
                         scores_from_trace, write_calibration)
from judge import FakeJudge
from navigate import NavigationConfig, eligible_units, navigate
from tree import Node


def leaf(i):
    return Node(i, i)


ROOT = Node("root", "r", (
    Node("bdsm", "BDSM", (leaf("bondage"), leaf("dominance"))),
    leaf("latex"),
))


def returnable(n):
    return n.id != "root"


class EligibilityTest(unittest.TestCase):
    units = [ROOT.children[0], *ROOT.children[0].children, ROOT.children[1]]

    def ids(self, scores, th=.5, margin=None):
        return [u.id for u in eligible_units(self.units, scores, th, margin)]

    def test_default_most_specific_wins(self):
        self.assertEqual(self.ids({"bdsm": .95, "bondage": .65, "dominance": .2, "latex": .1}),
                         ["bondage"])

    def test_margin_keeps_strong_parent_and_drops_inherited_children(self):
        scores = {"bdsm": .95, "bondage": .65, "dominance": .6, "latex": .1}
        self.assertEqual(self.ids(scores, margin=.2), ["bdsm"])
        # a child within the margin is specific evidence and still hides the parent
        self.assertEqual(self.ids({**scores, "bondage": .9}, margin=.2), ["bondage"])

    def test_negative_margin_rejected(self):
        with self.assertRaises(ValueError):
            NavigationConfig(specificity_margin=-.1)

    def test_navigate_applies_margin(self):
        j = FakeJudge({"bdsm": .95, "bondage": .65, "dominance": .6, "latex": .1})
        r = navigate(ROOT, "q", j, NavigationConfig(use_choice=False, returnable=returnable,
                                                    specificity_margin=.2))
        self.assertEqual([x.id for x in r.ranked], ["bdsm"])


class FitTest(unittest.TestCase):
    def rooms(self):
        # true concepts score >= .8; distractors land at .6-.7, so 0.75 separates them
        return [Room(f"r{i}", {"bdsm": .1, "bondage": .1, "dominance": .1, "latex": .1,
                               good: .85 + i * .01, bad: .6 + i * .01},
                     frozenset({good}))
                for i, (good, bad) in enumerate([("latex", "bondage"), ("bondage", "latex"),
                                                 ("dominance", "latex"), ("latex", "dominance")])]

    def test_fit_raises_threshold_and_reports_leave_one_out(self):
        result = Calibrator(ROOT, returnable).fit(self.rooms(), thresholds=(.5, .75), margins=(None,))
        self.assertEqual((result["tag_threshold"], result["specificity_margin"]), (.75, None))
        self.assertEqual(result["default"]["fp"], 4)
        self.assertEqual(result["in_sample"]["micro_f1"], 1.0)
        self.assertEqual(result["leave_one_out"]["micro_f1"], 1.0)
        self.assertEqual(result["fold_choices"], [{"tag_threshold": .75, "specificity_margin": None,
                                                   "folds": 4}])

    def test_ties_keep_the_default(self):
        rooms = [Room("a", {"latex": .95}, frozenset({"latex"})),
                 Room("b", {"bondage": .9}, frozenset({"bondage"}))]
        result = Calibrator(ROOT, returnable).fit(rooms)
        self.assertEqual((result["tag_threshold"], result["specificity_margin"]), (.5, None))

    def test_declared_concepts_always_count(self):
        room = Room("a", {"latex": .1}, frozenset({"bdsm"}), frozenset({"bdsm"}))
        self.assertEqual(Calibrator(ROOT, returnable).predict(room, .9, None), {"bdsm"})

    def test_needs_two_rooms(self):
        with self.assertRaises(ValueError):
            Calibrator(ROOT, returnable).fit(self.rooms()[:1])


class ReportTest(unittest.TestCase):
    def test_scores_from_trace_skip_choice_and_recovery(self):
        trace = [{"p": {"a": .1}}, {"reopened": ["x"], "p": {"z": 1}},
                 {"choice": ["a"], "p": {"a": 1.0}}, {"p": {"b": .7}}]
        self.assertEqual(scores_from_trace(trace), {"a": .1, "b": .7})

    def test_rooms_from_report(self):
        report = {"runs": [{"name": "nav", "rows": [
            {"case_id": "c1", "trace": [{"p": {"latex": .9}}]}]}]}
        cases = [{"id": "c1", "expected_concepts": ["latex"], "self_declared_concepts": ["bdsm"]}]
        (room,) = rooms_from_report(report, "nav", cases)
        self.assertEqual((room.scores, room.gold, room.declared),
                         ({"latex": .9}, frozenset({"latex"}), frozenset({"bdsm"})))
        with self.assertRaises(ValueError):
            rooms_from_report(report, "missing", cases)
        with self.assertRaises(ValueError):
            rooms_from_report({"runs": [{"name": "kw", "rows": []}]}, "kw", cases)

    def test_round_trip_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cal.json"
            write_calibration({"tag_threshold": .7, "specificity_margin": None}, path,
                              source="r.json", run="nav")
            self.assertEqual(load_calibration(path), {"tag_threshold": .7,
                                                      "specificity_margin": None})
            data = json.loads(path.read_text())
            path.write_text(json.dumps({**data, "tag_threshold": 2}))
            with self.assertRaises(ValueError):
                load_calibration(path)
            path.write_text(json.dumps({**data, "version": 99}))
            with self.assertRaises(ValueError):
                load_calibration(path)


class CliTest(unittest.TestCase):
    def test_fake_eval_calibrate_and_apply(self):
        import main
        with tempfile.TemporaryDirectory() as directory:
            report, cal = Path(directory) / "r.json", Path(directory) / "cal.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main.main(["eval", "--fake", "--output", str(report)],
                                           env_paths=[]), 0)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main.main(["calibrate", "--report", str(report), "--out",
                                            str(cal)], env_paths=[]), 0)
            self.assertIn("leave-one-out", out.getvalue())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main.main(["eval", "--fake", "--calibration", str(cal),
                                            "--output", str(report)], env_paths=[]), 0)
            self.assertEqual(main.main(["calibrate", "--report", str(report), "--run", "nope",
                                        "--out", str(cal)], env_paths=[]), 1)


if __name__ == "__main__":
    unittest.main()
