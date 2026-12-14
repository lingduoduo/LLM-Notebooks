import tempfile
import unittest
from pathlib import Path

import tree_builder as tb


class TreeBuildCacheTest(unittest.TestCase):
    def test_rebuild_embeds_only_new_texts_and_reuses_unchanged_descriptions(self):
        embedded, described = [], []
        def embed(texts):
            embedded.append(list(texts))
            return [[float(len(text)), 1.0] for text in texts]
        def describe(texts):
            described.append(list(texts))
            return "Specific topics: " + ", ".join(texts)
        def cluster(vectors, k, seed):
            return [0] * len(vectors)
        rows = [{"keyword": "alpha", "concept_id": "a"},
                {"keyword": "beta", "concept_id": "b"}]
        with tempfile.TemporaryDirectory() as directory:
            def build(current):
                cache = tb.TreeBuildCache(Path(directory), embed_model="test-embed", describe_model="test-llm",
                                          describe_prompt=tb.DESCRIBE_PROMPT)
                return tb.build_keyword_tree(current, embed, cluster, describe, clusters=1, cache=cache)
            first = build(rows)
            again = build(rows)
            self.assertEqual(first["tree"], again["tree"])
            self.assertEqual(embedded, [["alpha", "beta"]])
            self.assertEqual(len(described), 1)
            self.assertEqual(again["meta"]["build_cache"]["embedding_hits"], 2)
            self.assertEqual(again["meta"]["build_cache"]["description_hits"], 1)
            build(rows + [{"keyword": "gamma", "concept_id": "c"}])
            self.assertEqual(embedded[-1], ["gamma"])
            self.assertEqual(len(described), 2)
            # Deletions need no new embedding and can reuse a previously seen exact group.
            changed = build([{**rows[0], "concept_id": "updated"}])
            self.assertEqual(embedded, [["alpha", "beta"], ["gamma"]])
            self.assertEqual(changed["tree"]["children"][0]["children"][0]["concept_id"], "updated")

    def test_description_cache_includes_full_membership_model_and_prompt(self):
        calls = []
        def describe(examples):
            calls.append(list(examples))
            return "Concrete subjects"
        with tempfile.TemporaryDirectory() as directory:
            def cache(model="model-a", prompt="prompt-a"):
                return tb.TreeBuildCache(Path(directory), embed_model="embed", describe_model=model,
                                         describe_prompt=prompt)
            cache().describe(["example"], ["example", "tail-a"], describe)
            cache().describe(["example"], ["tail-a", "example"], describe)
            self.assertEqual(len(calls), 1)  # membership order alone is irrelevant
            cache().describe(["example"], ["example", "tail-b"], describe)
            cache("model-b").describe(["example"], ["example", "tail-a"], describe)
            cache(prompt="prompt-b").describe(["example"], ["example", "tail-a"], describe)
            self.assertEqual(len(calls), 4)

    def test_failures_and_empty_descriptions_are_not_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = tb.TreeBuildCache(Path(directory), embed_model="e", describe_model="d", describe_prompt="p")
            def fail(examples):
                raise RuntimeError("temporary failure")
            with self.assertRaises(RuntimeError):
                cache.describe(["a"], ["a"], fail)
            with self.assertRaises(ValueError):
                cache.describe(["a"], ["a"], lambda _: "  ")
            self.assertEqual(cache.describe(["a"], ["a"], lambda _: "Concrete topic"), "Concrete topic")
            self.assertEqual(cache.stats["description_misses"], 3)

    def test_embedding_cache_is_model_scoped_and_repairs_corrupt_files(self):
        calls = []
        def embed(texts):
            calls.append(list(texts))
            return [[1.0, 2.0] for _ in texts]
        with tempfile.TemporaryDirectory() as directory:
            def cache(model):
                return tb.TreeBuildCache(Path(directory), embed_model=model, describe_model="d", describe_prompt="p")
            self.assertEqual(cache("e1").embed(["a", "a"], embed), [[1.0, 2.0], [1.0, 2.0]])
            cache("e1").embed(["a"], embed)
            self.assertEqual(calls, [["a"]])
            for file in Path(directory).rglob("*.json"):
                file.write_text("broken json")
            cache("e1").embed(["a"], embed)
            cache("e2").embed(["a"], embed)
            self.assertEqual(calls, [["a"], ["a"], ["a"]])

    def test_invalid_embedding_batch_is_never_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = tb.TreeBuildCache(Path(directory), embed_model="e", describe_model="d", describe_prompt="p")
            for vectors in ([[float("nan")], [1.0]], [[True], [1.0]],
                            [[1.0], [2.0, 3.0]], []):
                with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                    cache.embed(["a", "b"], lambda _: vectors)
            self.assertEqual(list(Path(directory).rglob("*.json")), [])

    def test_build_cache_stats_are_per_build_even_with_reused_instance(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = tb.TreeBuildCache(Path(directory), embed_model="e", describe_model="d", describe_prompt="p")
            rows = [{"keyword": "a", "concept_id": "x"}]
            def build():
                return tb.build_keyword_tree(rows, lambda _: [[1.0]], lambda v, k, s: [0],
                                             lambda _: "Specific topic", cache=cache)
            build()
            second = build()["meta"]["build_cache"]
            self.assertEqual(second["embedding_misses"], 0)
            self.assertEqual(second["description_misses"], 0)
            self.assertEqual(second["embedding_hits"], 1)
