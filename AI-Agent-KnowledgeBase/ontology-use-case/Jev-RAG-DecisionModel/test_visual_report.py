import unittest

from visual_report import render_report


class VisualReportTest(unittest.TestCase):
    def run_fixture(self):
        return {"name": "navigation", "report": {"count": 1, "concepts": {
            "micro_f1": .5, "micro_recall": .5}}, "requests": 3,
            "judge_kind": "fake", "cost_estimated": True, "cost_usd": .001,
            "rows": [{"case_id": "one", "concept_ids": ["a", "extra"],
                      "trace": [{"judged": ["a", "branch"], "kept": ["a"],
                                 "pruned": ["branch"], "requests": 2},
                                {"choice": ["a", "extra"], "requests": 1}]}]}

    def test_evidence_sets_and_trace(self):
        html = render_report([self.run_fixture()], [{"id": "one", "subject": "Example",
                                                   "expected_concepts": ["a", "b"]}])
        for expected in ("50.0%", "Returned gold: a", "Missing gold: b",
                         "Extra predictions: extra", "Pruned branches: branch",
                         "Choice shortlist: a, extra", "Estimated cost: $0.001000",
                         "Offline fake judge", "<details>"):
            self.assertIn(expected, html)

    def test_untrusted_text_is_escaped(self):
        run = self.run_fixture()
        run["name"] = '<script>alert("x")</script>'
        run["rows"][0]["trace"][0]["pruned"] = ["<img src=x onerror=alert(1)>"]
        html = render_report([run], [])
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("Gold labels unavailable", html)

    def test_empty_runs_and_aggregate_baseline(self):
        self.assertIn("No completed runs", render_report([], []))
        run = self.run_fixture()
        run["rows"] = []
        self.assertIn("Per-case predictions unavailable", render_report([run], []))

    def test_negative_case_has_extra_but_no_missing_gold(self):
        html = render_report([self.run_fixture()], [{"id": "one", "expected_concepts": []}])
        self.assertIn("Missing gold: None", html)
        self.assertIn("Extra predictions: a, extra", html)
