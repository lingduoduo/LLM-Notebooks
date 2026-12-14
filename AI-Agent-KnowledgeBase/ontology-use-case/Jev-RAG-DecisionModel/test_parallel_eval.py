import threading
import time
import unittest

from evaluate import run_decisionrag
from jev import JevJudge
from judge import FakeJudge
from taxonomy_corpus import taxonomy_config


class SlowFake(FakeJudge):
    """Records peak concurrency; sleeps so rooms overlap."""
    active = 0
    peak = 0
    lock = threading.Lock()

    def binary(self, query, candidates, question):
        with SlowFake.lock:
            SlowFake.active += 1
            SlowFake.peak = max(SlowFake.peak, SlowFake.active)
        time.sleep(0.002)
        try:
            return super().binary(query, candidates, question)
        finally:
            with SlowFake.lock:
                SlowFake.active -= 1


def strip(run):
    return [{k: v for k, v in row.items() if k != "latency_s"} for row in run["rows"]]


class ParallelEvalTest(unittest.TestCase):
    def test_parallel_rows_match_sequential_in_order(self):
        config = taxonomy_config()
        sequential = run_decisionrag(FakeJudge(), config)
        parallel_judge = SlowFake()
        SlowFake.peak = 0
        parallel = run_decisionrag(parallel_judge, config, workers=4)
        self.assertGreater(SlowFake.peak, 1)  # rooms really overlapped
        a, b = strip(sequential), strip(parallel)
        for row in a + b:
            for stage in row["trace"]:
                stage.pop("latency_s", None)
        self.assertEqual(a, b)
        self.assertEqual(sequential["report"], parallel["report"])
        # every room's calls were folded back into the parent judge
        self.assertEqual(sum(1 for c in parallel_judge.calls if c[0] == "binary"),
                         sum(len([s for s in r["trace"] if "choice" not in s]) for r in b))

    def test_rejects_nonpositive_workers(self):
        with self.assertRaises(ValueError):
            run_decisionrag(FakeJudge(), taxonomy_config(), workers=0)


class JevForkTest(unittest.TestCase):
    def test_fork_keeps_settings_and_absorb_sums_usage(self):
        parent = JevJudge(lambda r: r, max_per_request=7, max_workers=3, provider="p",
                          rescore_top=2, max_request_bytes=999)
        child = parent.fork()
        for attr in ("transport", "model", "max_per_request", "max_workers", "provider",
                     "rescore_top", "max_request_bytes"):
            self.assertEqual(getattr(child, attr), getattr(parent, attr))
        self.assertEqual((child.requests, child.cost_usd), (0, 0.0))
        child.requests, child.cost_usd, child.cost_estimated = 3, 0.5, True
        child.models_seen.add("jev-x")
        parent.absorb(child)
        parent.absorb(child)
        self.assertEqual((parent.requests, parent.cost_usd, parent.cost_estimated),
                         (6, 1.0, True))
        self.assertEqual(parent.models_seen, {"jev-x"})


class FailureTest(unittest.TestCase):
    def test_room_failure_propagates_and_its_calls_still_count(self):
        class Boom(FakeJudge):
            def binary(self, query, candidates, question):
                super().binary(query, candidates, question)
                if "Damn" in query:
                    raise RuntimeError("upstream down")
                return {n.id: 0.0 for n in candidates}
        judge = Boom()
        with self.assertRaises(RuntimeError):
            run_decisionrag(judge, taxonomy_config(), workers=4)
        self.assertTrue(judge.calls)


if __name__ == "__main__":
    unittest.main()
