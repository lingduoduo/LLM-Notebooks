import unittest
from unittest import mock

import navigate as navigate_mod

from judge import FakeJudge
from navigate import NavigationConfig, navigate, score_units
from tree import Node


def leaf(i):
    return Node(i, i)


def tree():
    return Node("root", "root", (
        Node("A", "A", (leaf("a1"), leaf("a2"))),
        Node("B", "B", (Node("b1", "b1", (leaf("b1x"), leaf("b1y"))),)),
        leaf("c"),
    ))


class ChoiceStub(FakeJudge):
    def __init__(self, scores, answer):
        super().__init__(scores)
        self.answer = answer

    def choice(self, query, candidates, question):
        self.calls.append(("choice", tuple(n.id for n in candidates)))
        return dict(self.answer)


def ids(result):
    return [r.id for r in result.ranked]


class NavigateTest(unittest.TestCase):
    def test_pruned_branch_never_judged(self):
        j = FakeJudge({"A": .9, "a1": .8, "B": .05})
        navigate(tree(), "q", j, NavigationConfig())
        seen = {i for _, c in j.calls for i in c}
        self.assertFalse(seen & {"b1", "b1x", "b1y"})

    def test_uneven_depth_returns_leaves_at_any_level(self):
        j = FakeJudge({"A": .9, "a1": .8, "c": .7, "B": .9, "b1": .9, "b1y": .6})
        r = navigate(tree(), "q", j, NavigationConfig(use_choice=False))
        self.assertEqual(set(ids(r)), {"a1", "c", "b1y"})

    def test_keep_cap_k(self):
        kids = tuple(Node(f"n{i}", "x", (leaf(f"l{i}"),)) for i in range(5))
        j = FakeJudge({f"n{i}": .9 for i in range(5)})
        r = navigate(Node("root", "r", kids), "q", j, NavigationConfig(k=4))
        self.assertEqual(len(r.trace[0]["kept"]), 4)

    def test_level_budgets_navigate_deep_tree_without_scoring_pruned_leaves(self):
        root = Node("root", "corpus", tuple(
            Node(f"topic{i}", "topic", tuple(
                Node(f"doc{i}{j}", "document", (leaf(f"p{i}{j}"),)) for j in range(2)))
            for i in range(3)))
        scores = {f"topic{i}": .9 for i in range(3)}
        scores.update({f"doc{i}{j}": .8 for i in range(3) for j in range(2)})
        scores.update({f"p{i}{j}": .7 for i in range(3) for j in range(2)})
        judge = FakeJudge(scores)
        result = navigate(root, "q", judge, NavigationConfig(k=4, level_k=(2, 1), use_choice=False))
        self.assertEqual(ids(result), ["p00"])
        self.assertEqual([stage["budget"] for stage in result.trace], [2, 1, 4])
        self.assertEqual([stage["level"] for stage in result.trace], [0, 1, 2])
        self.assertEqual(judge.calls, [("binary", ("topic0", "topic1", "topic2")),
                                       ("binary", ("doc00", "doc01", "doc10", "doc11")),
                                       ("binary", ("p00",))])

    def test_nonpositive_branch_budgets_are_rejected(self):
        for kwargs in ({"k": 0}, {"k": -1}, {"level_k": (2, 0)}, {"level_k": (-1,)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NavigationConfig(**kwargs)

    def test_floor_keeps_top_one(self):
        r = navigate(tree(), "q", FakeJudge({"A": .2, "B": .15}), NavigationConfig())
        self.assertEqual(r.trace[0]["kept"], ["A"])

    def test_below_floor_stops(self):
        j = FakeJudge({"A": .05, "B": .05, "c": .05})
        r = navigate(tree(), "q", j, NavigationConfig())
        self.assertEqual(r.ranked, [])
        self.assertNotIn("choice", [m for m, _ in j.calls])
        self.assertEqual(len(j.calls), 1)

    def test_internal_node_returnable_when_no_child_passes(self):
        cfg = NavigationConfig(returnable=lambda n: n.is_leaf or n.id == "A", use_choice=False)
        r = navigate(tree(), "q", FakeJudge({"A": .9, "a1": .2, "a2": .1}), cfg)
        self.assertEqual(ids(r), ["A"])
        r = navigate(tree(), "q", FakeJudge({"A": .9, "a1": .8, "a2": .1}), cfg)
        self.assertEqual(ids(r), ["a1"])

    def test_unjudged_children_do_not_block_tagging_at_zero_threshold(self):
        cfg = NavigationConfig(k=1, tag_threshold=0.0, use_choice=False,
                               returnable=lambda n: n.is_leaf or n.id in ("A", "B"))
        j = FakeJudge({"A": .9, "B": .8, "a1": .5, "a2": .5})
        r = navigate(tree(), "q", j, cfg)
        self.assertIn("B", ids(r))
        self.assertNotIn("A", ids(r))
        self.assertFalse({i for _, c in j.calls for i in c} & {"b1"})

    def test_choice_reorders_only_top_m(self):
        j = ChoiceStub({"A": .9, "a1": .9, "a2": .8, "c": .7}, {"a2": .7, "a1": .3})
        r = navigate(tree(), "q", j, NavigationConfig(m=2))
        self.assertEqual(ids(r), ["a2", "a1", "c"])
        self.assertIsNone(r.ranked[2].p_mul)
        self.assertEqual(r.ranked[0].p_mul, .7)
        self.assertIn("choice", r.trace[-1])

    def test_choice_skipped_for_single_tag(self):
        j = FakeJudge({"A": .9, "a1": .8})
        r = navigate(tree(), "q", j, NavigationConfig())
        self.assertEqual(ids(r), ["a1"])
        self.assertNotIn("choice", [m for m, _ in j.calls])

    def test_choice_skips_shortlists_with_fewer_than_two_options(self):
        for m in (0, 1):
            judge = FakeJudge({"x": .9, "y": .8})
            result = score_units([leaf("x"), leaf("y")], "q", judge, NavigationConfig(m=m))
            with self.subTest(m=m):
                self.assertEqual(ids(result), ["x", "y"])
                self.assertTrue(all(item.p_mul is None for item in result.ranked))
                self.assertEqual([kind for kind, _ in judge.calls], ["binary"])

    def test_negative_choice_shortlist_is_rejected(self):
        with self.assertRaises(ValueError):
            NavigationConfig(m=-1)

    def test_choice_missing_option_is_zero(self):
        j = ChoiceStub({"A": .9, "a1": .9, "a2": .8, "c": .7}, {"a2": 1.0})
        r = navigate(tree(), "q", j, NavigationConfig())
        self.assertEqual(ids(r), ["a2", "a1", "c"])
        self.assertEqual(r.ranked[1].p_mul, 0.0)

    def test_score_units_separate_calls_once_per_unit(self):
        units = [leaf("x"), leaf("y"), leaf("z")]
        j = FakeJudge({"x": .9, "y": .8, "z": .7})
        score_units(units, "q", j, NavigationConfig(), separate=True)
        binaries = [c for m, c in j.calls if m == "binary"]
        self.assertEqual([len(c) for c in binaries], [1, 1, 1])
        j = FakeJudge({"x": .9, "y": .8, "z": .7})
        score_units(units, "q", j, NavigationConfig())
        self.assertEqual([c for m, c in j.calls if m == "binary"], [("x", "y", "z")])

    def test_score_units_separate_parallel_matches_sequential(self):
        units = [leaf(f"u{i}") for i in range(20)]
        scores = {u.id: (i * 37 % 20) / 20 for i, u in enumerate(units)}
        cfg = NavigationConfig(use_choice=False)
        j = FakeJudge(scores)
        with mock.patch("navigate.ThreadPoolExecutor", wraps=navigate_mod.ThreadPoolExecutor) as tp:
            sep = score_units(units, "q", j, cfg, separate=True)
        tp.assert_called_once_with(max_workers=8)
        binaries = sorted(c for m, c in j.calls if m == "binary")
        self.assertEqual(binaries, sorted((u.id,) for u in units))
        seq = score_units(units, "q", FakeJudge(scores), cfg)
        self.assertEqual(list(sep.trace[0]["p"].items()), list(seq.trace[0]["p"].items()))
        self.assertEqual(sep.ranked, seq.ranked)
        self.assertEqual(sep.trace[0]["requests"], 20)

    def test_passage_profile_keeps_top_documents_even_with_low_absolute_scores(self):
        root = Node("root", "corpus", (
            Node("doc-a", "A", (leaf("a1"), leaf("a2"))),
            Node("doc-b", "B", (leaf("b1"), leaf("b2"))),
            Node("doc-c", "C", (leaf("c1"),)),
        ))
        judge = FakeJudge({"doc-a": .2, "doc-b": .15, "doc-c": .05,
                           "a1": .4, "a2": .1, "b1": .45, "b2": .3, "c1": .99})
        config = navigate_mod.retrieval_config(k=2, r=3, use_choice=False)
        result = navigate(root, "q", judge, config)
        self.assertEqual(ids(result), ["b1", "a1", "b2"])
        self.assertEqual(result.trace[0]["kept"], ["doc-a", "doc-b"])
        self.assertNotIn("c1", {i for _, candidates in judge.calls for i in candidates})

    def test_global_top_r_and_choice_preserve_binary_scores_and_tail(self):
        root = Node("root", "corpus", (
            Node("doc-a", "A", (leaf("a1"), leaf("a2"))),
            Node("doc-b", "B", (leaf("b1"), leaf("b2"))),
        ))
        judge = ChoiceStub({"doc-a": .9, "doc-b": .8, "a1": .6, "a2": .3,
                            "b1": .7, "b2": .5}, {"a1": .9, "b1": .1})
        result = navigate(root, "q", judge, navigate_mod.retrieval_config(k=2, r=3, m=2))
        self.assertEqual(ids(result), ["a1", "b1", "b2"])
        self.assertEqual([item.p_bin for item in result.ranked], [.6, .7, .5])
        self.assertEqual([item.p_mul for item in result.ranked], [.9, .1, None])
        self.assertEqual(judge.calls[-1], ("choice", ("b1", "a1")))

    def test_bounded_top_r_ties_preserve_judged_order(self):
        units = [leaf(str(i)) for i in range(100)]
        result = score_units(units, "q", FakeJudge({n.id: .8 for n in units}),
                             NavigationConfig(r=3, use_choice=False))
        self.assertEqual(ids(result), ["0", "1", "2"])

    def test_negative_top_r_is_rejected(self):
        with self.assertRaises(ValueError):
            NavigationConfig(r=-1)

    def test_top_r_caps_units(self):
        units = [leaf(i) for i in "wxyz"]
        j = FakeJudge({"w": .9, "x": .8, "y": .7, "z": .6})
        r = score_units(units, "q", j, NavigationConfig(r=2, use_choice=False))
        self.assertEqual(ids(r), ["w", "x"])

    def test_trace_has_latency_and_requests(self):
        j = FakeJudge({"A": .9, "a1": .9, "a2": .8})
        r = navigate(tree(), "q", j, NavigationConfig())
        for stage in r.trace:
            self.assertGreaterEqual(stage["latency_s"], 0)
            self.assertEqual(stage["requests"], 1)

    def test_requests_attribute_delta(self):
        class Counting(FakeJudge):
            requests = 10

            def binary(self, *a):
                self.requests += 3
                return super().binary(*a)

        r = navigate(tree(), "q", Counting({"A": .9, "a1": .9}), NavigationConfig(use_choice=False))
        self.assertEqual(r.trace[0]["requests"], 3)

    def test_paper_nolan_example(self):
        root = Node("root", "r", (
            Node("nolan", "n", (leaf("n1"), leaf("n2"))),
            Node("memento", "m", (leaf("m1"), leaf("m2"), leaf("m3"))),
            Node("gladiator", "g", (leaf("g1"), leaf("g2"))),
        ))
        j = ChoiceStub({"nolan": .81, "memento": .96, "gladiator": .07,
                        "m1": .9, "n2": .6, "m2": .4}, {"m1": .8, "n2": .2})
        cfg = NavigationConfig(k=2, tag_threshold=0.0, r=3, m=2)
        r = navigate(root, "q", j, cfg)
        seen = {i for _, c in j.calls for i in c}
        self.assertFalse(seen & {"g1", "g2"})
        self.assertEqual(len(r.ranked), 3)
        self.assertEqual(r.ranked[0].id, "m1")
        self.assertTrue(all(i[0] in "nm" for i in ids(r)))


class RecoveryTest(unittest.TestCase):
    """Opt-in re-opening of pruned branches when the kept ones yield weak evidence."""

    def root(self):
        # Gladiator looks lexically closer to the query than Memento, the real answer.
        return Node("root", "corpus", (
            Node("gladiator", "Gladiator (2000 film)", (leaf("g1"), leaf("g2"))),
            Node("memento", "Memento (film)", (leaf("m1"), leaf("m2"))),
            Node("cats", "Cats", (leaf("c1"),)),
        ))

    SCORES = {"gladiator": .8, "memento": .6, "cats": .1, "g1": .2, "g2": .1, "m1": .95}

    def config(self, **kw):
        return navigate_mod.retrieval_config(k=1, m=0, **kw)

    def test_disabled_by_default_and_pruned_branch_never_judged(self):
        j = FakeJudge(self.SCORES)
        r = navigate(self.root(), "q", j, self.config())
        self.assertEqual(ids(r)[0], "g1")
        self.assertFalse({"m1", "m2"} & {i for _, c in j.calls for i in c})

    def test_weak_result_reopens_best_pruned_branch_once(self):
        j = FakeJudge(self.SCORES)
        r = navigate(self.root(), "q", j, self.config(recover=1, recover_below=.5))
        self.assertEqual(ids(r)[0], "m1")
        stage = next(st for st in r.trace if st["judgment"] == "recovery")
        self.assertEqual(stage["reopened"], ["memento"])
        self.assertEqual(stage["best_returnable"], .2)
        judged = [i for _, c in j.calls for i in c]
        self.assertNotIn("c1", judged)  # only the requested number of branches re-open
        self.assertEqual(judged.count("m1"), 1)
        recovered = [st for st in r.trace if st.get("recovery")]
        self.assertEqual([st["level"] for st in recovered], [1])

    def test_strong_result_skips_recovery(self):
        j = FakeJudge({**self.SCORES, "g1": .9})
        r = navigate(self.root(), "q", j, self.config(recover=2, recover_below=.5))
        self.assertFalse(any(st["judgment"] == "recovery" for st in r.trace))
        self.assertEqual(len(j.calls), 2)

    def test_reopened_branches_from_one_level_share_a_request(self):
        j = FakeJudge({**self.SCORES, "m1": .3, "c1": .4})
        r = navigate(self.root(), "q", j, self.config(recover=2, recover_below=.5))
        recovered = [st for st in r.trace if st.get("recovery")]
        self.assertEqual(len(recovered), 1)
        self.assertEqual(set(recovered[0]["judged"]), {"m1", "m2", "c1"})
        self.assertEqual(ids(r)[0], "c1")

    def test_deep_reopened_branch_keeps_level_budget(self):
        root = Node("root", "r", (
            Node("A", "A", (Node("A1", "A1", (leaf("x"),)), Node("A2", "A2", (leaf("y"),)))),
        ))
        j = FakeJudge({"A": .9, "A1": .9, "A2": .8, "x": .1, "y": .9})
        r = navigate(root, "q", j, navigate_mod.retrieval_config(k=1, m=0, recover=1))
        self.assertEqual(ids(r)[0], "y")
        self.assertEqual([st["level"] for st in r.trace if st.get("recovery")], [2])

    def test_negative_budget_rejected(self):
        with self.assertRaises(ValueError):
            NavigationConfig(recover=-1)


if __name__ == "__main__":
    unittest.main()
