import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import tree_builder as tb
from tree_maintenance import update_keyword_tree

SQUARE = [(0, 0), (0, 1), (1, 0), (1, 1)]
POS = {**{f"a{j}": SQUARE[j] for j in range(4)},
       **{f"b{j}": (10 + x, y) for j, (x, y) in enumerate(SQUARE)},
       **{f"a{j}": (0.5, 0.4 + 0.01 * j) for j in range(4, 12)},
       **{f"z{j}": (100 + j * 0.1, 100) for j in range(6)}}


def embed(keywords):
    return [list(map(float, POS[k])) for k in keywords]


def kmeans(vectors, k, seed):
    coarse = [int(v[0] // 5) for v in vectors]
    regions = sorted(set(coarse))
    if len(regions) > 1:
        return [regions.index(c) % k for c in coarse]
    return [i % k for i in range(len(vectors))]


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, keywords):
        self.calls.append(sorted(keywords))
        return "about " + ", ".join(sorted(keywords))


def rows(*keywords, concept="c"):
    return [{"keyword": k, "concept_id": concept} for k in keywords]


def leaves(node):
    if "keyword" in node:
        return [node]
    return [x for c in node["children"] for x in leaves(c)]


BASE = rows("a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3")


def base_tree():
    return tb.build_keyword_tree(BASE, embed, kmeans, Recorder(), clusters=2)


def update(old, current, describe=None, **kw):
    return update_keyword_tree(old, current, embed, kmeans, describe or Recorder(), **kw)


class UpdateKeywordTreeTest(unittest.TestCase):
    def test_unchanged_corpus_reuses_every_description(self):
        old = base_tree()
        describe = Recorder()
        new = update(old, BASE, describe)
        self.assertEqual(new["tree"], old["tree"])
        self.assertEqual(describe.calls, [])
        log = new["meta"]["maintenance"]["last_update"]
        self.assertEqual((log["added"], log["removed"], log["redescribed"]), (0, 0, 0))

    def test_new_keyword_routes_to_nearest_cluster_and_keeps_ids(self):
        old = base_tree()
        snapshot = copy.deepcopy(old)
        describe = Recorder()
        new = update(old, BASE + rows("a4"), describe)
        self.assertEqual(old, snapshot)  # input untouched
        a_cluster, b_cluster = new["tree"]["children"]
        self.assertIn("a4", [x["keyword"] for x in leaves(a_cluster)])
        self.assertEqual(b_cluster, old["tree"]["children"][1])
        added = next(x for x in leaves(new["tree"]) if x["keyword"] == "a4")
        self.assertEqual(added["id"], "kw008")
        old_ids = {x["keyword"]: x["id"] for x in leaves(old["tree"])}
        self.assertTrue(all(old_ids[x["keyword"]] == x["id"]
                            for x in leaves(new["tree"]) if x["keyword"] != "a4"))
        self.assertEqual(describe.calls, [["a0", "a1", "a2", "a3", "a4"]])
        self.assertIn("a4", a_cluster["representative_keywords"])

    def test_leaf_ids_are_never_reused_after_deletion(self):
        old = base_tree()
        new = update(old, [r for r in BASE if r["keyword"] != "b3"] + rows("a4"))
        ids = [x["id"] for x in leaves(new["tree"])]
        self.assertNotIn("kw007", ids)
        self.assertIn("kw008", ids)
        self.assertEqual(new["meta"]["maintenance"]["last_update"]["removed"], 1)

    def test_emptied_cluster_is_removed(self):
        new = update(base_tree(), rows("a0", "a1", "a2", "a3"))
        self.assertEqual([c["id"] for c in new["tree"]["children"]], ["c0"])
        self.assertEqual(new["meta"]["maintenance"]["last_update"]["removed_clusters"], 1)
        self.assertEqual(new["meta"]["counts"]["clusters"], 1)

    def test_concept_mapping_is_refreshed_without_redescribing(self):
        describe = Recorder()
        current = [{**r, "concept_id": "new"} if r["keyword"] == "a0" else r for r in BASE]
        new = update(base_tree(), current, describe)
        leaf = next(x for x in leaves(new["tree"]) if x["keyword"] == "a0")
        self.assertEqual(leaf["concept_id"], "new")
        self.assertEqual(describe.calls, [])
        self.assertEqual(new["meta"]["maintenance"]["last_update"]["concept_changes"], 1)

    def test_far_away_batch_becomes_new_top_cluster(self):
        new = update(base_tree(), BASE + rows(*[f"z{j}" for j in range(5)]))
        tops = new["tree"]["children"]
        self.assertEqual([c["id"] for c in tops], ["c0", "c1", "c2"])
        self.assertEqual(sorted(x["keyword"] for x in leaves(tops[2])),
                         [f"z{j}" for j in range(5)])
        self.assertEqual(new["meta"]["maintenance"]["last_update"]["new_clusters"], 1)

    def test_lone_outlier_is_attached_but_reported(self):
        new = update(base_tree(), BASE + rows("z0"))
        log = new["meta"]["maintenance"]["last_update"]
        self.assertEqual((log["forced_outliers"], log["new_clusters"]), (1, 0))
        self.assertEqual(len(new["tree"]["children"]), 2)

    def test_overflowing_cluster_is_split_locally(self):
        old = base_tree()
        new = update(old, BASE + rows(*[f"a{j}" for j in range(4, 9)]))
        a_cluster, b_cluster = new["tree"]["children"]
        self.assertEqual([c["id"] for c in a_cluster["children"]], ["c0.0", "c0.1"])
        self.assertEqual(len(leaves(a_cluster)), 9)
        self.assertEqual(b_cluster, old["tree"]["children"][1])
        self.assertEqual(new["meta"]["maintenance"]["last_update"]["resplit_clusters"], 1)
        self.assertFalse(any(i["severity"] == "error" for i in new["meta"]["quality"]["issues"]))

    def test_already_oversized_cluster_is_split_only_when_it_grows(self):
        old = base_tree()
        old["meta"]["split_over"] = 2  # both 4-member clusters exceed it from the start
        new = update(old, BASE + rows("a4"))
        self.assertEqual(new["tree"]["children"][1], old["tree"]["children"][1])
        self.assertEqual(new["meta"]["maintenance"]["last_update"]["resplit_clusters"], 1)

    def test_churn_accumulates_and_recommends_rebuild(self):
        first = update(base_tree(), BASE + rows("a4"), rebuild_churn=0.2)
        m = first["meta"]["maintenance"]
        self.assertAlmostEqual(m["churn_since_build"], 1 / 8)
        self.assertFalse(m["rebuild_recommended"])
        second = update(first, BASE + rows("a5"), rebuild_churn=0.2)
        m = second["meta"]["maintenance"]
        self.assertEqual(m["updates"], 2)
        self.assertAlmostEqual(m["churn_since_build"], 3 / 8)  # a4 removed, a5 added
        self.assertTrue(m["rebuild_recommended"])

    def test_fallback_descriptions_are_retried(self):
        def broken(keywords):
            raise RuntimeError("down")
        old = tb.build_keyword_tree(BASE, embed, kmeans, broken, clusters=2)
        describe = Recorder()
        new = update(old, BASE, describe)
        self.assertEqual(len(describe.calls), 2)
        self.assertEqual(new["meta"]["counts"]["fallback_descriptions"], 0)

    def test_cache_skips_unchanged_embeddings(self):
        embedded = []
        def counting(keywords):
            embedded.append(list(keywords))
            return embed(keywords)
        with tempfile.TemporaryDirectory() as directory:
            cache = tb.TreeBuildCache(Path(directory), embed_model="t", describe_model="t",
                                      describe_prompt=tb.DESCRIBE_PROMPT)
            old = tb.build_keyword_tree(BASE, counting, kmeans, Recorder(), clusters=2, cache=cache)
            new = update_keyword_tree(old, BASE + rows("a4"), counting, kmeans, Recorder(),
                                      cache=cache)
        self.assertEqual(embedded[-1], ["a4"])
        self.assertEqual(new["meta"]["build_cache"]["embedding_hits"], 8)

    def test_rejects_structurally_broken_tree(self):
        old = base_tree()
        old["tree"]["children"][1]["id"] = "c0"
        with self.assertRaises(ValueError):
            update(old, BASE)


class UpdateTreeCliTest(unittest.TestCase):
    def test_fake_update_round_trip(self):
        import main
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tree.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main.main(["build-tree", "--fake", "--out", str(path)],
                                           env_paths=[]), 0)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main.main(["update-tree", "--fake", "--tree", str(path)], env_paths=[])
            self.assertEqual(code, 0)
            self.assertIn("+0 added, -0 removed", out.getvalue())
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["meta"]["maintenance"]["updates"], 1)


if __name__ == "__main__":
    unittest.main()
