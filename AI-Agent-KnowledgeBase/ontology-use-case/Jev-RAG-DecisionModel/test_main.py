import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jev
import main as cli
from judge import FakeJudge
from test_tree_builder import _Resp, http_error, ok_payload


class FailingJudge(FakeJudge):
    def binary(self, query, candidates, question):
        raise jev.JevError("503: upstream down")


class StatsTransport:
    hits, misses = 3, 4
    cache_dir = Path("stats-cache")


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("TYPESAFE_API_KEY", "OPENROUTER_API_KEY")}
    env.update(extra)
    return env


def run(argv, env_paths=()):
    # Hermetic: never load the real .env unless a test passes its own paths.
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv, env_paths=list(env_paths))
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_main_does_not_load_real_env_in_tests(self):
        with mock.patch.dict(os.environ, clean_env(), clear=True):
            code, _, _ = run(["tag", "x", "--fake"])
            self.assertEqual(code, 0)
            self.assertNotIn("TYPESAFE_API_KEY", os.environ)

    def test_main_loads_given_env_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text("TYPESAFE_API_KEY=fromfile\n")
            with mock.patch.dict(os.environ, clean_env(), clear=True):
                run(["tag", "x", "--fake"], env_paths=[p])
                self.assertEqual(os.environ["TYPESAFE_API_KEY"], "fromfile")

    def test_missing_key_exits_2(self):
        with mock.patch.dict(os.environ, clean_env(), clear=True):
            code, _, err = run(["tag", "x"])
        self.assertEqual(code, 2)
        self.assertIn("No Jev API key: set TYPESAFE_API_KEY or OPENROUTER_API_KEY "
                      "(or put it in .env), or pass --fake", err)

    def test_provider_selection_typesafe_preferred(self):
        env = clean_env(TYPESAFE_API_KEY="t", OPENROUTER_API_KEY="o")
        with mock.patch.dict(os.environ, env, clear=True):
            factory, transport = cli.make_judge_factory(False)
        self.assertEqual(factory().model, "jev-latest")
        self.assertEqual(factory().provider, "typesafe")
        self.assertEqual(transport.inner.endpoint, jev.TYPESAFE_ENDPOINT)
        self.assertEqual(transport.cache_dir, cli.CACHE_DIR / "typesafe")

    def test_provider_selection_openrouter_fallback(self):
        with mock.patch.dict(os.environ, clean_env(OPENROUTER_API_KEY="o"), clear=True):
            factory, transport = cli.make_judge_factory(False)
        self.assertEqual(factory().model, "typesafe/jev-1.13")
        self.assertEqual(factory().provider, "openrouter")
        self.assertEqual(transport.inner.endpoint, jev.ENDPOINT)
        self.assertEqual(transport.cache_dir, cli.CACHE_DIR / "openrouter")

    def test_provider_selection_none_returns_2(self):
        with mock.patch.dict(os.environ, clean_env(), clear=True):
            factory, transport = cli.make_judge_factory(False)
        self.assertIsNone(factory)

    def test_load_env_parses_and_does_not_override(self):
        text = ("# comment\n\nA_KEY=one\nexport B_KEY=\"two words\"\n"
                "C_KEY='three'\nD_KEY=keep\nnot a line\n")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / ".env"
            path.write_text(text)
            with mock.patch.dict(os.environ, {"D_KEY": "already"}, clear=True):
                cli.load_env(path)
                self.assertEqual(os.environ["A_KEY"], "one")
                self.assertEqual(os.environ["B_KEY"], "two words")
                self.assertEqual(os.environ["C_KEY"], "three")
                self.assertEqual(os.environ["D_KEY"], "already")
                cli.load_env(Path(d) / "missing.env")

    def test_tag_fake_prints_tags(self):
        code, out, _ = run(["tag", "bdsm dungeon", "--tags", "bdsm", "--fake"])
        self.assertEqual(code, 0)
        self.assertIn("p_bin", out)

    def test_eval_fake_writes_report(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.json"
            code, _, _ = run(["eval", "--mode", "all", "--fake", "--output", str(path)])
            self.assertEqual(code, 0)
            self.assertTrue(path.exists())
            self.assertTrue(path.with_suffix(".md").exists())

    def test_demo_fake_runs(self):
        code, out, _ = run(["demo", "--fake"])
        self.assertEqual(code, 0)
        self.assertIn("final passage ranking", out)

    def test_eval_jev_error_mid_run_writes_partial_report(self):
        built = []
        def factory(**kw):
            built.append(kw)
            return FakeJudge() if len(built) == 1 else FailingJudge()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(cli, "make_judge_factory", return_value=(factory, StatsTransport())):
            path = Path(d) / "report.json"
            code, out, err = run(["eval", "--mode", "all", "--output", str(path)])
            self.assertEqual(code, 1)
            self.assertIn("error: 503: upstream down", err)
            names = [r["name"] for r in json.loads(path.read_text())]
            self.assertEqual(names, ["decisionrag-navigate"])
            self.assertTrue(path.with_suffix(".md").exists())
        self.assertIn("cache: 3 hits, 4 misses", out)

    def test_tag_and_demo_jev_error_return_1(self):
        factory = lambda **kw: FailingJudge()
        with mock.patch.object(cli, "make_judge_factory", return_value=(factory, None)):
            for argv in (["tag", "x"], ["demo"]):
                code, _, err = run(argv)
                self.assertEqual(code, 1)
                self.assertIn("error: 503: upstream down", err)

    def test_flat_uses_one_request_for_all_units(self):
        built = []
        def factory(**kw):
            built.append(kw)
            return FakeJudge()
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(cli, "make_judge_factory", return_value=(factory, None)):
            run(["eval", "--mode", "flat", "--output", str(Path(d) / "r.json")])
            run(["tag", "x", "--mode", "flat"])
        self.assertEqual(built, [{"max_per_request": cli.FLAT_MAX_PER_REQUEST}] * 2)
        self.assertGreaterEqual(cli.FLAT_MAX_PER_REQUEST, 10_000)

    def test_real_judge_factory_flat_judge_is_unsplit(self):
        with mock.patch.dict(os.environ, clean_env(OPENROUTER_API_KEY="k"), clear=True):
            factory, transport = cli.make_judge_factory(False)
        self.assertEqual(factory().max_per_request, 50)
        self.assertEqual(factory(max_per_request=10_000).max_per_request, 10_000)

    def test_cli_level_budgets_and_choice_shortlist_reach_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            code, _, _ = run(["eval", "--fake", "--level-k", "2", "1",
                              "--choice-top", "0", "--output", str(path)])
            self.assertEqual(code, 0)
            rows = json.loads(path.read_text())[0]["rows"]
            for row in rows:
                self.assertEqual(row["trace"][0]["budget"], 2)
                self.assertTrue(all("choice" not in stage for stage in row["trace"]))

    def test_cli_context_budget_applies_to_flat_real_adapter(self):
        from test_jev import FakeTransport
        transport = FakeTransport()
        def factory(**kwargs):
            return jev.JevJudge(transport, **kwargs)
        with mock.patch.object(cli, "make_judge_factory", return_value=(factory, None)):
            code, _, err = run(["tag", "test", "--mode", "flat", "--no-choice",
                                "--max-request-bytes", "1000"])
        self.assertEqual(code, 0, err)
        self.assertGreater(len(transport.bodies), 1)
        self.assertTrue(all(len(json.dumps(body, ensure_ascii=False).encode("utf-8")) <= 1000
                            for body in transport.bodies))

    def test_demo_top_r_limits_passages_before_choice(self):
        code, out, err = run(["demo", "--fake", "--top-r", "1", "--choice-top", "5"])
        self.assertEqual(code, 0, err)
        final = out.split("final passage ranking:", 1)[1]
        self.assertIn("1. ", final)
        self.assertNotIn("2. ", final)
        self.assertNotIn("choice over", out)

    def test_cli_rejects_invalid_retrieval_budgets(self):
        for argv in (["demo", "--max-request-bytes", "0"],
                     ["demo", "--level-k", "0"], ["demo", "--choice-top", "256"],
                     ["demo", "--top-r", "-1"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as raised:
                run(argv)
            self.assertEqual(raised.exception.code, 2)

    def test_tag_and_demo_print_usage_for_real_judge(self):
        judge = jev.JevJudge(FakeTransportOK(), max_per_request=10_000)
        with mock.patch.object(cli, "make_judge_factory",
                               return_value=(lambda **kw: judge, StatsTransport())):
            for argv in (["tag", "bdsm dungeon", "--tags", "bdsm"], ["demo"]):
                code, out, _ = run(argv)
                self.assertEqual(code, 0)
                self.assertIn("nominal cost: $0.0", out)
                self.assertRegex(out, r"requests: \d+")
                self.assertIn("cache: 3 hits, 4 misses", out)


class FakeTransportOK:
    def __call__(self, body):
        answers = {}
        for name, q in body["questions"].items():
            if q["type"] == "noul":
                answers[name] = {"type": "noul", "noul": 0.6}
            else:
                opts = list(q["criteria"])
                answers[name] = {"type": "choice", "probabilities": {o: 1 / len(opts) for o in opts}}
        return {"answers": answers, "usage": {"cost": 0.0001}}



class KeywordTreeCliTests(unittest.TestCase):
    def build_fake(self, d, name="kt.json"):
        path = Path(d) / name
        with mock.patch.dict(os.environ, clean_env(), clear=True):
            code, out, err = run(["build-tree", "--fake", "--out", str(path)])
        self.assertEqual(code, 0, err)
        return path, out

    def test_build_cache_cli_reuses_completed_build(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tree.json"
            cache = Path(directory) / "cache"
            argv = ["build-tree", "--fake", "--out", str(output), "--build-cache", str(cache)]
            code, _, err = run(argv)
            self.assertEqual(code, 0, err)
            original = json.loads(output.read_text())["tree"]
            code, out, err = run(argv)
            self.assertEqual(code, 0, err)
            data = json.loads(output.read_text())
            self.assertEqual(data["tree"], original)
            self.assertEqual(data["meta"]["build_cache"]["embedding_misses"], 0)
            self.assertEqual(data["meta"]["build_cache"]["description_misses"], 0)
            self.assertIn("build cache", out)

    def test_tree_audit_needs_no_api_and_reports_generic_labels(self):
        data = {"tree": {"id": "root", "description": "All keywords", "children": [
            {"id": "group", "description": "各类文档", "children": [
                {"id": "term", "keyword": "alpha"}]}]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tree.json"
            path.write_text(json.dumps(data))
            with mock.patch.object(cli, "make_judge_factory", side_effect=AssertionError("no API")):
                code, out, err = run(["audit-tree", str(path)])
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["issues"][0]["code"], "generic_description")
            data["tree"]["children"][0]["id"] = "root"
            path.write_text(json.dumps(data))
            code, out, _ = run(["audit-tree", str(path)])
            self.assertEqual(code, 1)
            self.assertTrue(any(item["severity"] == "error" for item in json.loads(out)["issues"]))

    def test_build_tree_fake_writes_file(self):
        with tempfile.TemporaryDirectory() as d:
            path, out = self.build_fake(d)
            data = json.loads(path.read_text(encoding="utf-8"))
            meta = data["meta"]
            self.assertEqual(meta["llm_model"], "none")
            self.assertEqual(len(meta["keywords_sha256"]), 64)
            for key in ("embed_model", "describe_prompt", "built_at"):
                self.assertTrue(meta[key])
            self.assertEqual(data["tree"]["id"], "__root__")
            self.assertIn("fallback", out)
            self.assertIn("clusters", out)

    def test_build_tree_needs_no_jev_key(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, clean_env(), clear=True), \
                    mock.patch.object(cli, "make_judge_factory",
                                      side_effect=AssertionError("no jev factory")):
                code, _, _ = run(["build-tree", "--fake", "--out", str(Path(d) / "t.json")])
            self.assertEqual(code, 0)

    def test_build_tree_fake_default_out(self):
        self.assertEqual(cli.FAKE_TREE_PATH.name, "keyword_tree.fake.json")

    def test_tag_keywords_missing_tree_exits_2(self):
        missing = Path("/nonexistent-dir/keyword_tree.json")
        with mock.patch.object(cli, "KEYWORD_TREE_PATH", missing):
            code, out, err = run(["tag", "x", "--tree", "keywords", "--fake"])
        self.assertEqual(code, 2)
        self.assertIn(f"keyword tree not found at {missing}; run: python main.py build-tree", err)

    def test_tag_keywords_prints_concepts_in_brackets(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = self.build_fake(d)
            with mock.patch.object(cli, "KEYWORD_TREE_PATH", path):
                code, out, err = run(["tag", "bdsm dungeon", "--tags", "bdsm",
                                      "--tree", "keywords", "--fake"])
            self.assertEqual(code, 0, err)
            self.assertNotIn("is stale", err)
            self.assertRegex(out, r"\[[^\]]*\]")

    def test_tag_keywords_stale_warns(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = self.build_fake(d)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["meta"]["keywords_sha256"] = "0" * 64
            path.write_text(json.dumps(data), encoding="utf-8")
            with mock.patch.object(cli, "KEYWORD_TREE_PATH", path):
                code, _, err = run(["tag", "x", "--tree", "keywords", "--fake"])
            self.assertEqual(code, 0)
            self.assertIn("keyword tree is stale (keywords.csv changed); "
                          "run: python main.py build-tree", err)

    def test_eval_all_skips_keyword_runs_without_tree(self):
        missing = Path("/nonexistent-dir/keyword_tree.json")
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(cli, "KEYWORD_TREE_PATH", missing):
            code, out, err = run(["eval", "--mode", "all", "--fake",
                                  "--output", str(Path(d) / "r.json")])
        self.assertEqual(code, 0)
        self.assertIn(f"skipping keyword-tree runs: {missing} not found", out + err)
        self.assertNotIn("decisionrag-keyword-tree-navigate", out)

    def test_eval_all_includes_keyword_runs_with_tree(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = self.build_fake(d)
            with mock.patch.object(cli, "KEYWORD_TREE_PATH", path):
                code, out, _ = run(["eval", "--mode", "all", "--fake",
                                    "--output", str(Path(d) / "r.json")])
            self.assertEqual(code, 0)
            self.assertIn("decisionrag-keyword-tree-navigate", out)
            self.assertIn("decisionrag-keyword-flat", out)

    def test_flat_keyword_judge_uses_default_per_request(self):
        seen = []

        def factory(**kw):
            seen.append(kw)
            return FakeJudge()

        with tempfile.TemporaryDirectory() as d:
            path, _ = self.build_fake(d)
            with mock.patch.object(cli, "KEYWORD_TREE_PATH", path), \
                    mock.patch.object(cli, "make_judge_factory", return_value=(factory, None)):
                run(["eval", "--mode", "all", "--fake", "--output", str(Path(d) / "r.json")])
        self.assertEqual(seen[-2:], [{}, {}])
        self.assertIn({"max_per_request": cli.FLAT_MAX_PER_REQUEST}, seen)

    def test_tag_default_tree_is_taxonomy(self):
        args = cli.build_parser().parse_args(["tag", "x"])
        self.assertEqual(args.tree, "taxonomy")

    def test_tag_keywords_flat_uses_default_per_request(self):
        seen = []

        def factory(**kw):
            seen.append(kw)
            return FakeJudge()

        with tempfile.TemporaryDirectory() as d:
            path, _ = self.build_fake(d)
            with mock.patch.object(cli, "KEYWORD_TREE_PATH", path), \
                    mock.patch.object(cli, "make_judge_factory", return_value=(factory, None)):
                code, _, err = run(["tag", "x", "--tree", "keywords", "--mode", "flat"])
        self.assertEqual(code, 0, err)
        self.assertEqual(seen, [{}])

    def test_tag_keywords_prints_keyword_text_not_leaf_id(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = self.build_fake(d)
            leaf_ids = {"kw000", "kw001"}
            with mock.patch.object(cli, "KEYWORD_TREE_PATH", path):
                code, out, err = run(["tag", "nude topless", "--tree", "keywords",
                                      "--mode", "flat", "--fake"])
        self.assertEqual(code, 0, err)
        rows = [l for l in out.splitlines() if "[" in l and "source" not in l]
        self.assertTrue(rows)
        for line in rows:
            self.assertNotRegex(line, r"^kw\d{3}\b")
        self.assertTrue(any(l.startswith("nude [full_nudity]") for l in rows), out)

    def test_eval_keyword_error_keeps_first_keyword_run(self):
        built = []

        def factory(**kw):
            built.append(kw)
            return FakeJudge() if len(built) <= 5 else FailingJudge()

        with tempfile.TemporaryDirectory() as d:
            path, _ = self.build_fake(d)
            report = Path(d) / "r.json"
            with mock.patch.object(cli, "KEYWORD_TREE_PATH", path), \
                    mock.patch.object(cli, "make_judge_factory", return_value=(factory, None)):
                code, _, err = run(["eval", "--mode", "all", "--output", str(report)])
            self.assertEqual(code, 1)
            self.assertIn("wrote partial report (5 runs)", err)
            names = [r["name"] for r in json.loads(report.read_text())]
        self.assertEqual(names[-1], "decisionrag-keyword-tree-navigate")
        self.assertNotIn("decisionrag-keyword-flat", names)

    def test_build_tree_prints_level1_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            path, out = self.build_fake(d)
            data = json.loads(path.read_text(encoding="utf-8"))
        sizes = [len(_leaves(c)) for c in data["tree"]["children"]]
        self.assertIn("level-1 sizes: " + ", ".join(map(str, sizes)), out)
        self.assertEqual(sum(sizes), data["meta"]["counts"]["keywords"])

    def test_build_tree_fake_meta_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = self.build_fake(d)
            meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        self.assertEqual(meta["describer_status"], "fake")
        self.assertEqual(meta["kmeans_backend"], "fake")
        self.assertEqual(meta["llm_model"], "none")

    def test_build_tree_parses_csv_without_splitlines(self):
        raw = "keyword,concept_id,review_status\na\u2028b,c1,\n\"x\r\ny\",c2,\nz,c3,excluded\n".encode()
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "k.csv"
            csv_path.write_bytes(b"\xef\xbb\xbf" + raw)
            with mock.patch.object(cli, "KEYWORDS_CSV", csv_path):
                path, _ = self.build_fake(d)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(sorted(l["keyword"] for l in _leaves(data["tree"])),
                         ["a\u2028b", "x\r\ny"])
        self.assertEqual(data["meta"]["keywords_sha256"],
                         hashlib.sha256(b"\xef\xbb\xbf" + raw).hexdigest())

    def real_build(self, d, env, urlopen=None):
        path = Path(d) / "real.json"
        patches = [mock.patch.dict(os.environ, env, clear=True),
                   mock.patch("tree_builder.E5Embedder", FakeE5),
                   mock.patch("tree_builder.sklearn_kmeans", cli._fake_kmeans),
                   mock.patch("time.sleep")]
        if urlopen is not None:
            patches.append(mock.patch("urllib.request.urlopen", **urlopen))
        with contextlib.ExitStack() as stack:
            mocks = [stack.enter_context(p) for p in patches]
            code, out, err = run(["build-tree", "--out", str(path)])
        self.assertEqual(code, 0, err)
        meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        return meta, out, (mocks[-1] if urlopen is not None else None)

    def test_build_tree_rejected_key_meta(self):
        with tempfile.TemporaryDirectory() as d:
            meta, out, u = self.real_build(d, clean_env(OPENAI_API_KEY="k"),
                                           {"side_effect": http_error(401)})
        self.assertEqual(u.call_count, 1)
        self.assertEqual(meta["llm_model"], "none")
        self.assertEqual(meta["describer_status"], "rejected")
        self.assertEqual(meta["kmeans_backend"], "sklearn.KMeans")
        self.assertEqual(meta["kmeans_n_init"], 10)
        self.assertIn("OpenAI key rejected (401/403): all descriptions are keyword-list "
                      "fallbacks", out)
        self.assertNotIn("OpenAI tokens", out)

    def test_build_tree_no_key_meta(self):
        env = {k: v for k, v in clean_env().items() if k != "OPENAI_API_KEY"}
        with tempfile.TemporaryDirectory() as d:
            meta, out, _ = self.real_build(
                d, env, {"side_effect": AssertionError("no network")})
        self.assertEqual(meta["llm_model"], "none")
        self.assertEqual(meta["describer_status"], "no_key")
        self.assertIn("OPENAI_API_KEY not set", out)

    def test_build_tree_ok_key_meta(self):
        with tempfile.TemporaryDirectory() as d:
            meta, out, _ = self.real_build(
                d, clean_env(OPENAI_API_KEY="k"),
                {"side_effect": lambda *a, **k: _Resp(ok_payload("A group."))})
        self.assertEqual(meta["llm_model"], "gpt-4.1-mini")
        self.assertEqual(meta["describer_status"], "ok")
        self.assertEqual(meta["counts"]["fallback_descriptions"], 0)
        self.assertNotIn("rejected", out)


class FakeE5:
    model = "intfloat/e5-base-v2"

    def __call__(self, texts):
        return cli._fake_embed(texts)


def _leaves(node):
    if "keyword" in node:
        return [node]
    return [x for c in node["children"] for x in _leaves(c)]


if __name__ == "__main__":
    unittest.main()
