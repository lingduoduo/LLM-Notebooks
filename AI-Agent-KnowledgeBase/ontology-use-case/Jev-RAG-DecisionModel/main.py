"""CLI for the DecisionRAG prototype: tag a room, evaluate, or run the Nolan demo."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".cache" / "jev"
DEFAULT_OUTPUT = HERE / "out" / "report.json"
DEMO_CORPUS = HERE / "examples" / "nolan_corpus.json"
DEMO_QUERY = "Who is the main character in Christopher Nolan's film from the year 2000?"
DEMO_QUESTION = "Is the information needed to answer the user's question in Candidate {n}?"
NO_KEY = "No Jev API key: set TYPESAFE_API_KEY or OPENROUTER_API_KEY (or put it in .env), or pass --fake"
FLAT_MAX_PER_REQUEST = 10_000  # flat prefers one context; an explicit byte budget still applies

FAKE_TREE_PATH = HERE / "out" / "keyword_tree.fake.json"
TREE_MISSING = "keyword tree not found at {path}; run: python main.py build-tree"
TREE_STALE = "keyword tree is stale (keywords.csv changed); run: python main.py build-tree"

from jev import JevError  # noqa: E402
from keyword_corpus import KEYWORD_TREE_PATH, KEYWORDS_CSV  # noqa: E402
from judge import FakeJudge  # noqa: E402
from navigate import navigate, retrieval_config  # noqa: E402
from tree import Node  # noqa: E402
from tree_builder import DEFAULT_LLM_MODEL  # noqa: E402


def load_env(path) -> None:
    """Load KEY=VALUE lines from `path` into os.environ without overriding existing variables."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def make_judge_factory(fake: bool):
    """Return (factory, transport_or_None); factory(**judge_kwargs) builds a fresh judge.
    None if key missing."""
    if fake:
        return (lambda **kw: FakeJudge()), None
    from jev import PROVIDERS, CachedTransport, HttpTransport, JevJudge
    provider = next((p for p in PROVIDERS if os.environ.get(p.env_key)), None)
    if provider is None:
        return None, None
    http = HttpTransport(os.environ[provider.env_key], endpoint=provider.endpoint)
    transport = CachedTransport(http, CACHE_DIR / provider.name)

    def factory(**kw):
        return JevJudge(transport, model=provider.model, provider=provider.name, **kw)

    return factory, transport


def judge_kwargs(mode: str) -> dict:
    return {"max_per_request": FLAT_MAX_PER_REQUEST} if mode == "flat" else {}


def print_usage(judge) -> None:
    if hasattr(judge, "cost_usd"):
        label = "estimated cost" if judge.cost_estimated else "nominal cost"
        models = ", ".join(sorted(judge.models_seen)) or "unknown"
        print(f"provider: {judge.provider or 'unknown'}  model: {judge.model} (resolved: {models})")
        print(f"{label}: ${judge.cost_usd:.4f} (cached responses included; real spend = "
              f"cache misses)  requests: {judge.requests}")


def print_trace(trace: list[dict]) -> None:
    for i, st in enumerate(trace, 1):
        if "choice" in st:
            print(f"stage {i}: choice over {st['choice']}")
            print("  P(mul): " + ", ".join(f"{k}={v:.3f}" for k, v in st["p"].items()))
        elif "reopened" in st:
            best = st["best_returnable"]
            print(f"stage {i}: recovery (best result {fmt(best)} < {st['threshold']}), "
                  f"re-opened pruned {st['reopened']}")
            continue
        else:
            tag = " (recovery)" if st.get("recovery") else ""
            print(f"stage {i}: judged {len(st['judged'])} candidates{tag}")
            print("  P(yes): " + ", ".join(f"{k}={v:.3f}" for k, v in st["p"].items()))
            print(f"  kept:   {st['kept']}")
            print(f"  pruned: {st['pruned']}")
        print(f"  ({st['requests']} requests, {st['latency_s']:.2f}s)")


def fmt(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def check_keyword_tree(path):
    """Load the built keyword tree; (meta, root), or None if missing. Warns on stale."""
    from keyword_corpus import is_stale, load_keyword_tree
    try:
        meta, root = load_keyword_tree(path)
    except FileNotFoundError:
        return None
    if is_stale(meta, KEYWORDS_CSV):
        print(TREE_STALE, file=sys.stderr)
    return meta, root


def cmd_tag_keywords(args, factory) -> int:
    from keyword_corpus import keyword_config
    from taxonomy_corpus import tag_room
    loaded = check_keyword_tree(KEYWORD_TREE_PATH)
    if loaded is None:
        print(TREE_MISSING.format(path=KEYWORD_TREE_PATH), file=sys.stderr)
        return 2
    _, root = loaded
    from tree import walk
    leaves = {n.id: n for n in walk(root) if n.is_leaf}
    judge = factory()  # default 50 per request: 415 keywords in one request is too big
    config = keyword_config(use_choice=not args.no_choice, **navigation_kwargs(args))
    res = tag_room(root, judge, config, args.subject, args.tags,
                   self_declared=args.declared, mode=args.mode)
    print("keyword [concept]  p_bin  p_mul  source")
    for r in res.ranked:
        leaf = leaves.get(r.id)
        label = f"{leaf.description} [{leaf.payload.get('concept_id', '')}]" if leaf else r.id
        print(f"{label}  {fmt(r.p_bin)}  {fmt(r.p_mul)}  {r.source}")
    print_trace(res.trace)
    print_usage(judge)
    return 0


def cmd_tag(args, factory) -> int:
    if args.tree == "keywords":
        return cmd_tag_keywords(args, factory)
    from taxonomy_corpus import load_tree, tag_room, taxonomy_config
    _, root = load_tree()
    config = taxonomy_config(use_choice=not args.no_choice, **navigation_kwargs(args))
    judge = factory(**judge_kwargs(args.mode))
    res = tag_room(root, judge, config, args.subject, args.tags,
                   self_declared=args.declared, mode=args.mode)
    print("id  p_bin  p_mul  source")
    for r in res.ranked:
        print(f"{r.id}  {fmt(r.p_bin)}  {fmt(r.p_mul)}  {r.source}")
    print_trace(res.trace)
    print_usage(judge)
    return 0


def load_demo_tree(path: Path = DEMO_CORPUS) -> Node:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = tuple(
        Node(d["id"], d["title"],
             tuple(Node(p["id"], p["text"]) for p in d["passages"]))
        for d in data["documents"])
    return Node("__root__", "corpus", docs)


def cmd_demo(args, factory) -> int:
    root = load_demo_tree()
    config = retrieval_config(k=2, r=args.top_r if args.top_r is not None else 5,
                              m=args.choice_top if args.choice_top is not None else 5,
                              level_k=tuple(args.level_k), binary_question=DEMO_QUESTION,
                              recover=args.recover, recover_below=args.recover_below,
                              choice_question="Which candidate contains the information needed "
                                              "to answer the user's question?")
    print(f"Query: {DEMO_QUERY}\n")
    judge = factory()
    res = navigate(root, DEMO_QUERY, judge, config)
    print_trace(res.trace)
    print("\nfinal passage ranking:")
    texts = {n.id: n.description for d in root.children for n in d.children}
    for i, r in enumerate(res.ranked, 1):
        print(f"{i}. {r.id}  p_bin={fmt(r.p_bin)}  p_mul={fmt(r.p_mul)}  {texts[r.id]}")
    print_usage(judge)
    return 0


def print_corpus_tree(node: Node, depth: int = 0) -> None:
    for child in node.children:
        print("  " * depth + f"[{child.id}] {child.description[:110]}")
        print_corpus_tree(child, depth + 1)


def cmd_ask(args, factory) -> int:
    from structured_corpus import build_corpus_tree, load_documents, passage_text, structure_report
    root = build_corpus_tree(load_documents(args.docs), max_chars=args.max_passage_chars)
    if not root.children:
        print("no retrievable text found in --docs", file=sys.stderr)
        return 2
    report = structure_report(root)
    print("corpus: " + ", ".join(f"{v} {k}" for k, v in sorted(report["kinds"].items()))
          + "; structure from " + ", ".join(f"{k}={v}" for k, v in
                                           sorted(report["structure_sources"].items())))
    for warning in report["warnings"]:
        print(f"warning: {warning['code']}: {warning['detail']}", file=sys.stderr)
    if args.show_tree:
        print_corpus_tree(root)
    config = retrieval_config(k=args.k, r=args.top_r if args.top_r is not None else 5,
                              m=args.choice_top if args.choice_top is not None else 5,
                              level_k=tuple(args.level_k), binary_question=DEMO_QUESTION,
                              recover=args.recover, recover_below=args.recover_below,
                              choice_question="Which candidate contains the information needed "
                                              "to answer the user's question?")
    print(f"Query: {args.question}\n")
    judge = factory()
    res = navigate(root, args.question, judge, config)
    print_trace(res.trace)
    print("\nfinal passage ranking:")
    texts = passage_text(root)
    for i, r in enumerate(res.ranked, 1):
        where, text = texts.get(r.id, ("", r.id))
        print(f"{i}. {r.id}  p_bin={fmt(r.p_bin)}  p_mul={fmt(r.p_mul)}  [{where}] {text}")
    print_usage(judge)
    return 0


def keyword_tree_runs(factory, workers: int = 1, **navigation_options):
    """Yield the keyword-tree runs one at a time, so callers keep finished ones on error."""
    from evaluate import run_keyword_tree
    from keyword_corpus import keyword_config
    if check_keyword_tree(KEYWORD_TREE_PATH) is None:
        print(f"skipping keyword-tree runs: {KEYWORD_TREE_PATH} not found")
        return
    config = keyword_config(**navigation_options)
    yield run_keyword_tree(factory(), config, mode="navigate", workers=workers,
                           name="decisionrag-keyword-tree-navigate", tree_path=KEYWORD_TREE_PATH)
    # flat keeps the default 50 units per request (no FLAT_MAX_PER_REQUEST override)
    yield run_keyword_tree(factory(), config, mode="flat", workers=workers,
                           name="decisionrag-keyword-flat", tree_path=KEYWORD_TREE_PATH)


def cmd_eval(args, factory) -> int:
    from evaluate import run_baselines, run_decisionrag, write_report
    from taxonomy_corpus import taxonomy_config
    if args.mode == "all":
        plan = [("navigate", True, None), ("navigate", False, "decisionrag-navigate-no-choice"),
                ("flat", True, None), ("separate", True, None)]
    else:
        plan = [(args.mode, not args.no_choice, None)]
    runs = []
    try:
        for mode, choice, name in plan:
            config = taxonomy_config(use_choice=choice, **navigation_kwargs(args))
            runs.append(run_decisionrag(factory(**judge_kwargs(mode)), config, mode=mode, name=name,
                                        workers=args.workers))
        if args.mode == "all":
            # a calibration is fit on taxonomy runs; keyword-tree runs keep their defaults
            for run in keyword_tree_runs(factory, args.workers,
                                         **navigation_kwargs(args, calibrated=False)):
                runs.append(run)
    except JevError:
        write_report(runs, args.output)  # keep the runs that finished
        print(f"wrote partial report ({len(runs)} runs) to {args.output}", file=sys.stderr)
        raise
    if args.mode == "all":
        runs += run_baselines()
    write_report(runs, args.output)
    for r in runs:
        c = r["report"]["concepts"]
        kind = "est. cost" if r.get("cost_estimated") else "cost"
        print(f"{r['name']}: micro-F1={fmt(c['micro_f1'])} {kind}=${r['cost_usd']:.4f} "
              f"requests={r['requests']}")
    print(f"wrote {args.output}, {Path(args.output).with_suffix('.md')}, "
          f"and {Path(args.output).with_suffix('.html')}")
    return 0


def _fake_embed(keywords):
    return [[float(len(k)), float(ord(k[0]))] for k in keywords]


def _fake_kmeans(vectors, k, seed):
    return [i % k for i in range(len(vectors))]


def _fake_describe(keywords):
    return "Keywords about " + keywords[0]


def _no_describer(keywords):
    from tree_builder import DescriberUnavailable
    raise DescriberUnavailable("no OPENAI_API_KEY")


def _leaf_count(node: dict) -> int:
    return 1 if "keyword" in node else sum(_leaf_count(c) for c in node["children"])


def _tree_backends(args) -> dict:
    """Embedder, clusterer and describer for build-tree/update-tree, plus their metadata."""
    import tree_builder as tb
    describer = None
    if args.fake:
        embed, kmeans, describe = _fake_embed, _fake_kmeans, _fake_describe
        embed_model, llm_model, status = "fake", "none", "fake"
        kmeans_backend, n_init = "fake", None
    else:
        embed, kmeans = tb.E5Embedder(), tb.sklearn_kmeans
        embed_model = embed.model
        kmeans_backend, n_init = "sklearn.KMeans", tb.KMEANS_N_INIT
        key = os.environ.get("OPENAI_API_KEY")
        if key:
            describer = describe = tb.OpenAIDescriber(key, args.llm_model)
            llm_model, status = args.llm_model, "ok"
        else:
            print("OPENAI_API_KEY not set: using keyword-list descriptions for every node")
            describe, llm_model, status = _no_describer, "none", "no_key"
    cache = (tb.TreeBuildCache(args.build_cache, embed_model=embed_model,
                               describe_model="fake" if args.fake else llm_model,
                               describe_prompt=tb.DESCRIBE_PROMPT) if args.build_cache else None)
    return {"embed": embed, "kmeans": kmeans, "describe": describe, "describer": describer,
            "embed_model": embed_model, "llm_model": llm_model, "status": status,
            "kmeans_backend": kmeans_backend, "n_init": n_init, "cache": cache}


def _keyword_rows():
    """(rows, sha256 of the raw keywords.csv bytes)."""
    import csv
    import hashlib
    import io
    import tree_builder as tb
    raw = Path(KEYWORDS_CSV).read_bytes()  # hash the raw bytes; parse with csv's own newlines
    rows = tb.load_keyword_rows(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    return rows, hashlib.sha256(raw).hexdigest()


def _finish_tree_meta(meta: dict, b: dict) -> None:
    import datetime
    import tree_builder as tb
    c = meta["counts"]
    llm_described = c["clusters"] + c["subclusters"] - c["fallback_descriptions"]
    status, llm_model, describer = b["status"], b["llm_model"], b["describer"]
    if describer is not None:
        if describer.disabled:
            status = "rejected" if describer.disabled_code in (401, 403) else "unavailable"
        if llm_described == 0:
            llm_model = "none"  # no description came from the LLM
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    meta.update(embed_model=b["embed_model"], llm_model=llm_model, describer_status=status,
                kmeans_backend=b["kmeans_backend"], kmeans_n_init=b["n_init"],
                describe_prompt=tb.DESCRIBE_PROMPT)
    meta["updated_at" if "maintenance" in meta else "built_at"] = stamp
    b["status"], b["llm_described"] = status, llm_described


def cmd_build_tree(args, factory=None) -> int:
    import tree_builder as tb
    b = _tree_backends(args)
    out = Path(args.out) if args.out else (FAKE_TREE_PATH if args.fake else KEYWORD_TREE_PATH)
    rows, digest = _keyword_rows()
    cache, describer = b["cache"], b["describer"]
    tree = tb.build_keyword_tree(rows, b["embed"], b["kmeans"], b["describe"], clusters=args.clusters,
                                 leaf_size=args.leaf_size, csv_sha256=digest, cache=cache)
    meta = tree["meta"]
    _finish_tree_meta(meta, b)
    status, llm_described = b["status"], b["llm_described"]
    c = meta["counts"]
    tb.write_tree(tree, out)
    print(f"{c['keywords']} keywords -> {c['clusters']} clusters, {c['subclusters']} sub-clusters")
    print("level-1 sizes: " + ", ".join(str(_leaf_count(n)) for n in tree["tree"]["children"]))
    print(f"fallback descriptions: {c['fallback_descriptions']}")
    print(f"tree quality issues: {len(meta['quality']['issues'])} (see meta.quality)")
    if cache:
        print("build cache: " + json.dumps(meta["build_cache"], sort_keys=True))
    if describer is not None and llm_described == 0:
        if status == "rejected":
            print("OpenAI key rejected (401/403): all descriptions are keyword-list fallbacks")
        elif status == "unavailable":
            print(f"OpenAI describer unavailable (HTTP {describer.disabled_code}): "
                  "all descriptions are keyword-list fallbacks")
        else:
            print("OpenAI describer failed for every node: all descriptions are keyword-list "
                  "fallbacks")
    elif describer is not None:
        print(f"OpenAI tokens: {describer.prompt_tokens} prompt, "
              f"{describer.completion_tokens} completion")
    print(f"wrote {out}")
    return 0


def cmd_update_tree(args, factory=None) -> int:
    import tree_builder as tb
    from tree_maintenance import update_keyword_tree
    path = Path(args.tree) if args.tree else (FAKE_TREE_PATH if args.fake else KEYWORD_TREE_PATH)
    if not path.exists():
        print(TREE_MISSING.format(path=path), file=sys.stderr)
        return 2
    old = tb.read_tree(path)
    old_meta = old.get("meta", {})
    b = _tree_backends(args)
    if old_meta.get("embed_model") not in (None, b["embed_model"]):
        raise ValueError(f"tree was embedded with {old_meta['embed_model']!r}, not "
                         f"{b['embed_model']!r}; run build-tree instead")
    rows, digest = _keyword_rows()
    tree = update_keyword_tree(old, rows, b["embed"], b["kmeans"], b["describe"], cache=b["cache"],
                               csv_sha256=digest, novelty_quantile=args.novelty_quantile,
                               rebuild_churn=args.rebuild_churn)
    _finish_tree_meta(tree["meta"], b)
    out = Path(args.out) if args.out else path
    tb.write_tree(tree, out)
    m = tree["meta"]["maintenance"]
    u = m["last_update"]
    print(f"+{u['added']} added, -{u['removed']} removed, {u['concept_changes']} concept changes")
    print(f"routed {u['routed']} into existing clusters ({u['forced_outliers']} forced outliers), "
          f"{u['new_clusters']} new clusters, {u['resplit_clusters']} re-split, "
          f"{u['removed_clusters']} removed")
    print(f"re-described {u['redescribed']} changed clusters, retried "
          f"{u['retried_fallbacks']} fallback descriptions; churn since full build "
          f"{m['churn_since_build']:.1%}")
    if b["cache"]:
        print("build cache: " + json.dumps(tree["meta"]["build_cache"], sort_keys=True))
    for reason in m["rebuild_reasons"]:
        print(f"full rebuild recommended: {reason}; run: python main.py build-tree")
    print(f"wrote {out}")
    return 0


def cmd_calibrate(args, factory=None) -> int:
    from calibration import Calibrator, rooms_from_report, write_calibration
    from evaluate import load_benchmark
    from taxonomy_corpus import is_returnable, load_tree
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    rooms = rooms_from_report(report, args.run, load_benchmark()["cases"])
    _, root = load_tree()
    result = Calibrator(root, is_returnable).fit(rooms)
    write_calibration(result, args.out, source=str(args.report), run=args.run)

    def line(label, summary):
        print(f"{label:22s} micro-F1={summary['micro_f1']:.3f}  tp={summary['tp']} "
              f"fp={summary['fp']} fn={summary['fn']}")
    print(f"{args.run}: {result['rooms']} rooms, no model calls")
    line("default (0.5, none)", result["default"])
    line("in-sample (optimistic)", result["in_sample"])
    line("leave-one-out", result["leave_one_out"])
    print(f"chosen: tag_threshold={result['tag_threshold']} "
          f"specificity_margin={result['specificity_margin']}")
    print("fold choices: " + ", ".join(
        f"({c['tag_threshold']}, {c['specificity_margin']}) x{c['folds']}"
        for c in result["fold_choices"]))
    print(f"wrote {args.out}; apply with --calibration {args.out}")
    return 0


def cmd_audit_tree(args, factory=None) -> int:
    from tree_builder import read_tree
    from tree_quality import audit_keyword_tree
    result = audit_keyword_tree(read_tree(args.path))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(any(issue["severity"] == "error" for issue in result["issues"]))


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def navigation_kwargs(args, *, calibrated: bool = True) -> dict:
    options = {"level_k": tuple(args.level_k)}
    if calibrated and getattr(args, "calibration", None):
        from calibration import load_calibration
        options.update(load_calibration(args.calibration))
    if args.recover:
        options.update(recover=args.recover, recover_below=args.recover_below)
    if args.choice_top is not None:
        options["m"] = args.choice_top
    if args.top_r is not None:
        options["r"] = args.top_r
    return options


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, *, retrieval=True):
        sp.add_argument("--fake", action="store_true", help="use the offline FakeJudge")
        sp.add_argument("--rescore-top", type=int, choices=[0, *range(2, 51)], default=0,
                        metavar="N", help="jointly rescore top N candidates after split binary screening (0 disables)")

        if retrieval:
            sp.add_argument("--max-request-bytes", type=positive_int,
                            help="UTF-8 JSON request budget; split binary pools but never choice")
            sp.add_argument("--level-k", type=positive_int, nargs="+", default=(), metavar="K",
                            help="branch budgets from root children down; deeper levels use default k")
            sp.add_argument("--top-r", type=nonnegative_int, metavar="R",
                            help="global inferred-result limit before choice reranking (0 selects none)")
            sp.add_argument("--choice-top", type=int, choices=range(256), metavar="N",
                            help="final choice shortlist size; 0 or 1 skips reranking")
            sp.add_argument("--recover", type=nonnegative_int, default=0, metavar="N",
                            help="if the best result scores below --recover-below, re-open the N "
                                 "best pruned branches once (0 disables)")
            sp.add_argument("--recover-below", type=float, default=0.5, metavar="P",
                            help="score under which pruning recovery triggers")

    t = sub.add_parser("tag", help="tag one room")
    t.add_argument("subject")
    t.add_argument("--tags", nargs="*", default=[])
    t.add_argument("--declared", nargs="*", default=[])
    t.add_argument("--mode", choices=["navigate", "flat", "separate"], default="navigate")
    t.add_argument("--no-choice", action="store_true")
    t.add_argument("--tree", choices=["taxonomy", "keywords"], default="taxonomy")
    t.add_argument("--calibration", type=Path, help="calibration file from the calibrate command")
    common(t)
    t.set_defaults(func=cmd_tag)

    d = sub.add_parser("demo", help="Nolan running example on a document/passage tree")
    common(d)
    d.set_defaults(func=cmd_demo)

    q = sub.add_parser("ask", help="answer-passage retrieval over your own md/html/txt/json files")
    q.add_argument("question")
    q.add_argument("--docs", type=Path, nargs="+", required=True,
                   help="files or directories; folders and URL paths become tree levels")
    q.add_argument("--k", type=positive_int, default=3, help="branches kept per level")
    q.add_argument("--max-passage-chars", type=positive_int, default=700)
    q.add_argument("--show-tree", action="store_true", help="print the recovered tree")
    common(q)
    q.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval", help="evaluate on the labeled test rooms")
    e.add_argument("--mode", choices=["navigate", "flat", "separate", "all"], default="navigate")
    e.add_argument("--no-choice", action="store_true")
    e.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    e.add_argument("--calibration", type=Path, help="calibration file from the calibrate command")
    e.add_argument("--workers", type=positive_int, default=4,
                   help="rooms evaluated concurrently (1 = sequential); results are identical")
    common(e)
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser("build-tree", help="build the keyword tree from keywords.csv (no Jev key)")
    b.add_argument("--clusters", type=positive_int, default=20)
    b.add_argument("--leaf-size", type=positive_int, default=5)
    b.add_argument("--out", type=Path, default=None)
    b.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    b.add_argument("--build-cache", type=Path, help="reuse content-addressed embedding/description artifacts")
    common(b, retrieval=False)
    b.set_defaults(func=cmd_build_tree)
    u = sub.add_parser("update-tree", help="apply keywords.csv changes to an existing keyword tree")
    u.add_argument("--tree", type=Path, default=None, help="tree to update (default: the built tree)")
    u.add_argument("--out", type=Path, default=None, help="write here instead of in place")
    u.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    u.add_argument("--build-cache", type=Path, help="reuse content-addressed embedding/description artifacts")
    u.add_argument("--novelty-quantile", type=float, default=0.99,
                   help="new keywords farther from every centroid than this quantile of existing "
                        "member distances are novel")
    u.add_argument("--rebuild-churn", type=float, default=0.3,
                   help="recommend a full rebuild once (added+removed)/base reaches this")
    common(u, retrieval=False)
    u.set_defaults(func=cmd_update_tree)
    c = sub.add_parser("calibrate", help="fit tag threshold/specificity offline from an eval report")
    c.add_argument("--report", type=Path, default=DEFAULT_OUTPUT)
    c.add_argument("--run", default="decisionrag-navigate", help="run name inside the report")
    c.add_argument("--out", type=Path, default=HERE / "out" / "calibration.json")
    c.set_defaults(func=cmd_calibrate)
    a = sub.add_parser("audit-tree", help="inspect a keyword tree without model calls")
    a.add_argument("path", type=Path)
    a.set_defaults(func=cmd_audit_tree)
    return p


def main(argv: list[str] | None = None, env_paths: list[Path] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if env_paths is None:
        env_paths = [HERE.parents[2] / ".env", HERE / ".env"]  # repo root, then local
    for path in env_paths:
        load_env(path)
    if args.command in ("build-tree", "update-tree", "audit-tree", "calibrate"):
        try:
            return args.func(args)  # these commands do not use a Jev judge
        except (ValueError, OSError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    factory, transport = make_judge_factory(args.fake)
    judge_options = {}
    if args.rescore_top:
        judge_options["rescore_top"] = args.rescore_top
    if args.max_request_bytes is not None:
        judge_options["max_request_bytes"] = args.max_request_bytes
    if factory is not None and judge_options:
        base_factory = factory
        factory = lambda **kw: base_factory(**judge_options, **kw)
    if factory is None:
        print(NO_KEY, file=sys.stderr)
        return 2
    try:
        code = args.func(args, factory)
    except JevError as e:
        print(f"error: {e}", file=sys.stderr)
        code = 1
    if transport is not None:
        print(f"cache: {transport.hits} hits, {transport.misses} misses ({transport.cache_dir})")
    return code


if __name__ == "__main__":
    sys.exit(main())
