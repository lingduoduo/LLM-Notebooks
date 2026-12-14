# DecisionRAG prototype (Jev)

A small, stdlib-only Python prototype of **DecisionRAG** ("Retriever-Free Retrieval: Navigating Documents with Decision Models", [arXiv:2610.35868](https://arxiv.org/abs/2610.35868)).

## Core idea

- No whole-corpus similarity search: walk the corpus tree level by level.
- At each level one decision-model (Jev) pass judges all candidates together in a shared context and keeps the promising branches; pruned branches are never expanded.
- An optional multiple-choice pass reorders the head of the final shortlist.

## Step by step

Run everything from this directory:

```
cd AI-Agent-KnowledgeBase/ontology-use-case/Jev-RAG-DecisionModel
```

1. **Run the tests**, offline and with no key (about 80 tests, under a second):

   ```
   python3 -m unittest discover
   ```

2. **Try it offline** with the fake judge, to check that the taxonomy commands work end to end. Its scores are meaningless, and `eval` skips the keyword-tree runs unless a real `trees/keyword_tree.json` exists:

   ```
   python3 main.py demo --fake
   python3 main.py eval --mode all --fake
   ```

3. **Add your key.** Put `TYPESAFE_API_KEY=...` in the repo-root `.env` (see [Setup](#setup)). The CLI loads it automatically.

4. **Tag one room live.** This is the quickest check that the key and the API work:

   ```
   python3 main.py tag "Private show with cosplay and latex" --tags bdsm lingerie
   ```

   You should see the ranked tags (`costume_roleplay`, `latex`, `lingerie`, …), then one trace block per stage: categories, then groups, then concepts, then the choice step. The last lines show `resolved: jev-…`, about 4 requests and about $0.0001.

5. **Run the paper's example live:**

   ```
   python3 main.py demo
   ```

   Stage 1 judges the three documents. Only *Memento (film)* is kept, and *Gladiator (2000 film)* is pruned despite sharing "2000" and "film" with the query. Stage 2 scores Memento's passages, and the Leonard Shelby passage ranks first (P(yes) ≈ 0.98). The run takes 3 requests.

6. **Run the full evaluation:**

   ```
   python3 main.py eval --mode all
   ```

   This runs navigate, navigate without choice, flat and separate over the 28 labeled rooms, plus the keyword and MiniLM baselines. It sends about 2,200 requests (most of them from `separate` mode), takes a few minutes, and costs about 4–5¢. Use `--mode navigate` for a single run of about 100 requests.

7. **Read the results** in `out/report.md`: one row per run, plus per-slice micro-F1. `out/report.json` holds every room's tags, scores and navigation trace. [RESULTS.md](RESULTS.md) records the first live run and what it showed.

8. **Rerun for free.** Repeating the same command is served from `.cache/jev/`, and the last line should show `0 misses`. The reported cost stays nonzero because it is nominal (see [Cache](#cache)). To force fresh calls, delete `.cache/jev/typesafe/`.

9. **Try the auto-built keyword tree** (optional). Build it, then tag a room against it:

   ```
   python3 main.py build-tree        # needs sentence-transformers + scikit-learn; OPENAI_API_KEY optional
   python3 main.py tag "bdsm dungeon" --tags bdsm --tree keywords
   ```

   See [Auto-built keyword tree](#auto-built-keyword-tree). `build-tree --fake` checks only the build wiring offline: it writes `out/keyword_tree.fake.json`, while `tag --tree keywords` and `eval` read `trees/keyword_tree.json`, so `eval --mode all --fake` skips the keyword-tree runs until a real tree is built.

## Auto-built keyword tree

Instead of the hand-written taxonomy, the navigator can walk a tree built automatically from `keywords.csv` (all rows except `review_status == "excluded"`). `build-tree` embeds the keywords, clusters them with k-means (20 top clusters, large ones split again), and writes one description per cluster. Leaves are the keywords, with ids `kw000`, `kw001`, … in `keywords.csv` row order (so odd characters like `s&m` or emoji never become Jev criteria keys); each leaf keeps its `keyword` text and its `concept_id`, the latter only so the evaluator can score the result. The taxonomy is never used to build the tree.

```
python3 main.py build-tree [--clusters 20] [--leaf-size 5] [--out PATH] [--llm-model gpt-4.1-mini] [--fake]
python3 main.py tag "bdsm dungeon" --tags bdsm --tree keywords
python3 main.py eval --mode all
```

- `build-tree` writes `trees/keyword_tree.json` (`out/keyword_tree.fake.json` with `--fake`). It needs no Jev key. `meta` records the sha256 of `keywords.csv`, the embedding model, the k-means backend (`sklearn.KMeans`, or `fake`) and its `n_init`, the LLM model (`none` if no description came from it), `describer_status` (`ok`, `no_key`, `rejected`, `unavailable`, or `fake`), the describe prompt and the build date. It prints cluster counts, the level-1 cluster sizes, how many descriptions used the fallback, and OpenAI token totals. The e5 model is loaded from the local Hugging Face cache only (`build-tree` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` unless already set), so download it once beforehand.
- `OPENAI_API_KEY` is optional. With it, an OpenAI model writes each cluster description. Without it, if the key is rejected (401/403), the model is unknown (404) or the quota is used up (429 `insufficient_quota`), the describer stops after the first such answer, the build still completes, and each node's description falls back to `Terms such as: <first 8 keywords>`. A rejected key prints `OpenAI key rejected (401/403): all descriptions are keyword-list fallbacks`.
- Real builds need extra dependencies, used only by `build-tree`: `sentence-transformers` (model `intfloat/e5-base-v2`), `scikit-learn` and `numpy`. The tests and every other command stay stdlib-only; `--fake` uses offline stand-ins.
- `tag --tree keywords` prints each keyword with its concept in brackets. If the tree file is missing it exits 2 and tells you to run `build-tree`.
- `eval --mode all` adds `decisionrag-keyword-tree-navigate` and `decisionrag-keyword-flat` when the tree file exists, and otherwise prints a skip note.
- If `keywords.csv` changed after the build, `tag` and `eval` warn `keyword tree is stale (keywords.csv changed); run: python main.py build-tree` and carry on.

## Setup

Python 3.10+, no dependencies.

Put a key in the repo-root `.env` (gitignored) or export it:

```
TYPESAFE_API_KEY=...      # preferred: calls TypeSafe directly (https://api.typesafe.ai/v1/systemone)
OPENROUTER_API_KEY=...    # fallback: OpenRouter, model typesafe/jev-1.13
```

`TYPESAFE_API_KEY` wins if both are set; variables already in the environment are not overridden by `.env`. The TypeSafe provider uses the unpinned alias `jev-latest`; each response reports the resolved version (e.g. `jev-1.14.0`), which is printed after `tag`/`demo` runs and recorded in `out/report.json` and `out/report.md`. TypeSafe returns no cost, so cost is an **estimated cost** (input tokens x $0.042 per 1M).

Add `--fake` to any command to use an offline lexical stand-in judge (no key, no network; useful for smoke tests, not for quality).

## Commands

```
python3 main.py tag "bdsm dungeon" --tags bdsm --declared orientation --mode navigate [--no-choice]
python3 main.py eval --mode all [--output out/report.json]
python3 main.py demo
```

- `tag SUBJECT`: tags one room against the adult-content taxonomy; prints `id p_bin p_mul source`, then each stage's trace. `--mode` is `navigate`, `flat` (every unit judged in one shared-context request) or `separate` (one request per unit). With the real judge it also prints the provider, resolved model version(s), the nominal (or estimated) cost, requests, and cache hits/misses.
- `eval`: runs the labeled test rooms. `--mode all` runs navigate, navigate without choice, flat, separate, plus the keyword and MiniLM baselines, and writes `out/report.json` and `out/report.md` (per-run micro/macro-F1, exact match, negative FP rate, Hit@1, MRR, mean latency per room, nominal cost, requests). If a Jev call fails mid-eval, the CLI prints `error: ...`, writes the report for the runs already finished, and exits 1.
- `demo`: the paper's running example ("Who is the main character in Christopher Nolan's film from the year 2000?") on a document -> passage tree in `examples/nolan_corpus.json`. Prints each stage's P(yes), kept and pruned branches, and the final passage ranking.

## Tests

```
python3 -m unittest discover -v
```

Tests are offline and need no key.

## Cache

Every Jev response is cached under `.cache/jev/<provider>/` (keyed by the request), so rerunning an identical eval costs nothing; responses that fail to parse are never cached. After a real run the CLI prints cache hits and misses. Reported cost is a **nominal cost (cached responses included; real spend = cache misses)**. `.cache/` and `out/` are gitignored.

## Plugging in another corpus

Build a tree of `tree.Node(id, description, children)` where each description is what the judge sees (a title for a document, the text for a passage), then pick a `NavigationConfig` (`k`, thresholds, `binary_question` containing `{n}`, and `returnable` to say which nodes can be answers) and call `navigate(root, query, judge, config)`. `main.py`'s `load_demo_tree` is a ten-line example.

## Shared-context refinement for split levels

Section 3.4 of [DecisionRAG](https://arxiv.org/pdf/2610.35868) suggests
comparing screening finalists together after a large level is split into requests.
Enable this optional refinement with:

```
python3 main.py tag "Private show with cosplay and latex" --rescore-top 50
python3 main.py eval --mode navigate --rescore-top 50
```

`--rescore-top N` accepts 0 (default, disabled) or 2–50. After a binary pool
exceeds the judge's request size, its top N candidates are judged again in one
shared binary context. Their scores replace their screening scores; other scores
remain available, so a finalist whose score drops can fall below another candidate.
Ties use corpus order. This adds exactly one request per split binary call, counted
in stage traces, costs, and the existing cache. It never splits the final choice
request or adds calls to unsplit pools. In `--fake` mode the option has no effect.
For Python callers, use `JevJudge(..., rescore_top=50)`; the shortlist must fit
`max_per_request`.

This is an opt-in quality/cost tradeoff, not a measured accuracy improvement for
this taxonomy. Compare evaluations with and without the flag before adopting it;
shared rescoring does not calibrate scores of candidates left outside its context.

## Visual evidence report

Every `eval` also writes a self-contained `out/report.html` (or an HTML sibling
of `--output`). Open it locally to compare case counts, retrieval requests,
gold-concept recall, micro-F1 and cost. Expand each case to inspect returned,
missing and extra concepts alongside the stage-by-stage expanded and pruned
branches. No server, JavaScript, or additional dependencies are needed.

```
python3 main.py eval --mode all --fake
open out/report.html
```

Fake-judge runs are labeled as wiring checks, not model-quality measurements.
A missing gold concept is not automatically a pruning failure: scoring and
thresholds can also omit it. Baselines without per-case rows show aggregate
metrics only. The blue candidate flow and green returned-evidence emphasis borrow
Figure 1's information-flow idea without claiming equal model capabilities.

The comparison table at the top shows recall bars and returned/missing gold-label
counts for every mode, with links to the detailed traces. On narrow screens,
scroll the table horizontally; case details continue to fit the viewport.

To run the optional browser acceptance checks using an existing Chrome install:

```
uv run --with playwright python check_visual_report.py out/report.html --browser '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
```

This checks offline rendering at 1440px and 390px, page overflow, run navigation,
and keyboard expansion/collapse. Screenshots are saved next to the report under
`browser-check/`. Playwright is needed only for this optional check; report
creation and viewing remain dependency-free.

## Binary screening and compact choice reranking

Figure 3 of [DecisionRAG](https://arxiv.org/pdf/2610.35868) uses two distinct
probability contracts:

- Binary screening asks all relevance questions against shared state. Its
  candidate probabilities are independent and are never normalized across
  candidates: scores such as 0.96, 0.81 and 0.07 may sum to 1.84.
- Choice reranking compares a shortlist in one unsplit request. Each passage
  appears only once, in `state.candidates`; the option descriptions refer to
  `Candidate N in state.candidates`, preserving the original node IDs as response
  keys. This removes repeated passage text from the request.

The adapter validates that choice scores are finite probabilities, contain no
unknown option IDs, and sum to one within an absolute tolerance of 0.001. It
preserves the scores as returned rather than renormalizing a malformed answer.
Omitted zero-probability options remain supported when the returned mass still
sums to one. Both fresh and cached responses are checked; invalid legacy cache
entries are fetched again. This follows the [TypeSafe Choice response
contract](https://docs.typesafe.ai/primitives/choice).

Choice requests accept 2–255 unique options and are never split into separately
normalized distributions. An empty `JevJudge.choice` returns `{}` without a call;
a singleton returns its deterministic probability of 1 without a call.
Navigation skips reranking when `NavigationConfig(m=0)` or `m=1`, retaining the
binary ranking and leaving `p_mul` unset. Negative `m` is rejected.

Offline payload measurement: a 20-passage fixture with IDs `f"p{i}"`, descriptions
`f"Passage {i}: " + "evidence " * 120`, query `Which passage answers the question?`,
and choice question `Which candidate is most relevant?` shrank from **44,175** to
**22,976 UTF-8 JSON bytes (48.0%)**, using Python's default `json.dumps` formatting.
This measures request size, not model tokens, latency, or retrieval accuracy.
The changed choice request shape has a new cache key; binary request keys remain
the same. Validate live retrieval quality before relying on the compact prompt
for a new corpus.

## Context budgets and per-level navigation

Binary screening has no 255-option limit. `max_per_request` is an operational
batch-size setting (default 50), not a limit on the candidate pool. Binary chunks
run concurrently, their independent P(Yes) scores are merged in corpus order,
and the navigator chooses branches globally at that level. It never computes a
softmax across candidates or searches the entire corpus by similarity.

For variable-length descriptions, set a request-size budget as well:

```
python3 main.py tag "Private show with cosplay and latex" --tags bdsm latex --level-k 6 4 --choice-top 5 --max-request-bytes 32768
python3 main.py eval --mode navigate --level-k 6 4 --choice-top 5 --max-request-bytes 32768
```

- `--max-request-bytes` bounds the full UTF-8 JSON body, including the model,
  query, candidate descriptions, binary questions, and JSON escaping. Binary
  packing accounts for these costs incrementally; requests are checked before
  dispatch. Count and byte limits both apply. The default is no byte limit.
  This is a serialized-request budget, **not an exact tokenizer/context-window
  limit**; choose it conservatively for the model and corpus.
- `--level-k 6 4` keeps at most 6 internal branches at level 0 (the root's
  children), then 4 at level 1. Later levels fall back to `NavigationConfig.k`
  (4 for taxonomy tagging, 2 for the demo). Existing threshold/floor rules still
  apply. Budgets are positive integers. Traversal supports uneven trees, and
  never judges descendants of a pruned branch.
- `--choice-top 5` runs one final multiple-choice comparison over at most 5
  returned candidates. Values 0 or 1 skip it; the Jev maximum remains 255.
  Neither choice nor the optional joint binary rescore is split when it exceeds
  the byte budget: reduce the shortlist or increase the budget instead.
- A single binary candidate that cannot fit causes an error before any screening
  requests for that pool are sent. Text is not silently truncated. If the final
  choice/rescore is oversized, earlier screening calls may already have run.
- Flat mode respects an explicit byte budget too; its preference for one shared
  request does not override the cap. `--fake` applies navigation/shortlist
  budgets but does not simulate Jev request-size packing.

For another corpus, supply `Node(id, description, children)` nodes with short
topic/document/section summaries and passage text at the leaves:

```python
judge = JevJudge(transport, max_request_bytes=32768, max_workers=8)
config = NavigationConfig(level_k=(8, 4, 2), k=2, r=10, m=5)
result = navigate(root, query, judge, config)
```

The navigation trace records the zero-based `level`, effective `budget`, and
`judgment` kind (`parallel_binary` or final `multiple_choice`). Existing defaults
preserve the previous traversal. Larger early-level budgets are a recall/cost
tradeoff; accuracy improvements need evaluation on held-out cases.

## Global passage selection

For document/passage retrieval as in Figure 2, use the dedicated configuration:

```python
from navigate import navigate, retrieval_config

config = retrieval_config(k=4, level_k=(8, 4), r=10, m=5)
result = navigate(root, query, judge, config)
```

This ranks branches by P(Yes) and keeps top-k regardless of their absolute
scores, then selects the **global top-r leaves across the retained documents**.
Finally, one optional choice request reorders only the top `min(m, r)` passages;
the remaining binary-ranked tail and the original `p_bin` scores are preserved.
It does not apply the taxonomy tag threshold to passage retrieval. On an
irrelevant query it can still return the best available passages; it is not an
abstaining classifier. Taxonomy tagging retains its existing thresholds.

The Nolan demo uses this retrieval configuration:

```
python3 main.py demo --level-k 2 --top-r 3 --choice-top 2
python3 main.py demo --fake --top-r 1
```

`--top-r` is also available for `tag` and `eval`, where it caps inferred results
after taxonomy thresholds and before choice. Explicit self-declarations are
added by the taxonomy adapter afterward and are not removed by this cap. Zero
selects no inferred results; negative values are rejected. Without the flag,
taxonomy tagging remains uncapped and the demo returns at most five passages.

For bounded k/r, selection uses heaps instead of fully sorting every candidate:
O(n log k) branch selection and O(n log r) passage selection, with O(r) auxiliary
space for the passage shortlist. Equal-score candidates retain their judged
order; pruned branches are listed in corpus order in the trace. When `r=None`,
all eligible results are still sorted and returned.

An offline 100,000-leaf fixture (`p0` through `p99999`, scores
`((i * 7919) % 100003) / 100003`, tag threshold 0, r=10, choice disabled)
produced identical top-10 IDs before and after this change. Starting
`tracemalloc` after allocating the nodes and score map, the selection call's
peak allocation fell from 4,801,576 to 4,832 bytes. This is selection workspace,
not total corpus memory, and does not demonstrate lower API latency or better
retrieval accuracy. Eligibility checks still visit every scored candidate.

Ranking evaluation now includes **every gold-positive query** in Hit@1/MRR,
including empty and missing prediction rows as zero-valued misses. This avoids
hiding queries lost to pruning or thresholds. Regenerated ranking metrics can
therefore be lower than archived reports in `RESULTS.md`; those historical
numbers have not been recomputed.

## Reuse tree-build work and inspect routing descriptions

For evolving keyword corpora, enable the optional content-addressed build cache:

```
python3 main.py build-tree --build-cache .cache/tree-build
python3 main.py audit-tree trees/keyword_tree.json
```

`--build-cache PATH` reuses embeddings by exact keyword text and embedding-model
identifier, and summaries by describer model, prompt, ordered examples and the
**complete cluster membership**. A changed member outside the 60-item prompt
sample still invalidates the summary. Adding text computes only its missing
embedding; deleted rows disappear from the newly built tree. Changes to concept
mappings are read from current rows, never recovered from the embedding cache.
Repeated text in one embedding batch is computed once. Cache writes are atomic;
malformed entries are recomputed, inconsistent vector dimensions are rejected,
and failed/empty descriptions and invalid vector batches are not stored. Fallback descriptions are retried on the next
build rather than cached as successful model output.

`meta.build_cache` and CLI output report hits/misses for each build, even when a
Python caller reuses the cache object. Embedding counters count unique texts;
description counters count cluster requests. Caching is opt-in, so existing
build commands retain their refresh behavior. Models/preprocessing are part of
the cache identity: use pinned model identifiers, a fresh cache directory, or a
cache-version bump when changing backend behavior. Old artifacts remain on disk
until the cache directory is cleared.

Clustering still runs on the current vectors each time. This is reuse of expensive
build artifacts, **not incremental topology maintenance**: if clustering changes
many memberships, many summaries must be regenerated. Leaf IDs remain based on
current CSV row order and are not durable document identities. The cache does
not add a similarity-search step at query time. Corpora with existing document,
section or topic structure can continue to supply that structure directly as
`Node` trees.

To improve the information presented at a routing node, new builds sample
centroid-distance quantiles rather than taking only the nearest 60 members.
Both the center and farthest member are included; up to eight representative
keywords are stored separately and appended to the summary when loading the
navigation tree. This gives the decision model concrete member evidence even
when a summary is broad. Sampling centroid distance is a heuristic: it does not
guarantee semantic diversity, multilingual coverage or a faithful summary, and
it increases routing-context size. Existing tree files without representatives
continue to load with their original descriptions. Concept IDs are never used
to embed, summarize, select examples, or route.

`meta.quality` records depth, fan-out and mechanically detected issues. The
`audit-tree` command recomputes these diagnostics for old or edited trees without
calling a model. It flags blank/generic/fallback descriptions, unusually wide or
empty branches and invalid/duplicate IDs. Structural errors produce exit code 1;
quality warnings produce exit code 0. A report with no issues is **not a semantic
quality certification** (`semantic_quality_evaluated` is false). Use held-out
retrieval cases and human review to assess whether labels support good routing.
The builder also rejects missing clustering labels and non-finite, missing or
inconsistently shaped embedding vectors instead of silently dropping content.

Offline smoke check, without any API key:

```
python3 main.py build-tree --fake --build-cache .cache/tree-build-fake --out out/tree.fake.json
python3 main.py build-tree --fake --build-cache .cache/tree-build-fake --out out/tree.fake.json
python3 main.py audit-tree out/tree.fake.json
```

On the current 415-keyword fixture, an unchanged second fake build reused all
415 embeddings and 115 cluster descriptions, with zero embedding/description
misses. These are reuse counts, not a measured live cost, latency or accuracy gain.
Fake and real backends have separate model namespaces even when sharing a cache
directory. The committed production tree is not replaced by this smoke check.

## Incremental tree maintenance

`build-tree` re-clusters the whole corpus, so even one new keyword can move many
memberships and invalidate their summaries. `update-tree` instead applies the
`keywords.csv` diff to the existing tree:

```
python3 main.py update-tree --build-cache .cache/tree-build      # in place
python3 main.py update-tree --fake --tree out/keyword_tree.fake.json
```

- **Durable identity.** Leaves are matched by keyword text and keep their ids.
  New leaves get fresh ids after the highest existing one, and deleted ids are
  never reused. Concept mappings are refreshed from the current rows.
- **Routing, not re-clustering.** Each new keyword goes to the nearest top-level
  centroid, then to the nearest sub-cluster. Centroids are computed from the
  surviving members before any insertion, so the result does not depend on row
  order. This is an offline build step; query time still uses no similarity search.
- **Novelty.** A keyword whose distance to its nearest centroid exceeds the
  `--novelty-quantile` (default 0.99) of all existing members' distances to their
  own centroid is novel. If there are at least `leaf_size` novel keywords, they
  form new top-level clusters (`c<next>`). Fewer are attached to the nearest
  cluster and counted as `forced_outliers`. The threshold is global because
  per-cluster radii are too noisy in e5 space.
- **Local re-split.** A cluster is re-split only when it grows past both
  `split_over` and its previous size, since k-means may leave oversized groups
  at build time. Empty clusters are removed.
- **Re-describe only what changed.** Summaries and representative terms are
  regenerated only for clusters whose membership changed, plus earlier
  `fallback` descriptions, which are retried. With `--build-cache`, unchanged
  keywords are not embedded again.
- **When to rebuild.** `meta.maintenance` records each update's diff and the
  accumulated churn, `(added + removed) / leaf count at the last full build`.
  At `--rebuild-churn` (default 0.3), or when top-level fan-out exceeds twice
  the configured cluster count, the command prints `full rebuild recommended`.
  Incremental routing never moves existing members between clusters, so cluster
  quality drifts as the corpus does; a periodic `build-tree` resets it. An
  update with a different embedding model is refused.

On the real 415-keyword tree, deleting 10 keywords and adding 4 in-domain terms
plus 5 finance terms gave this result. The 4 in-domain terms went to the expected
clusters, for example `latex catsuit` joined the latex cluster. The 5 finance
terms formed a new top-level cluster instead of joining adult-content clusters.
One cluster was re-split, and 21 changed clusters were re-described rather than
all 109. The separation was narrow: in-domain additions were at most 0.484 from a
centroid, finance terms at least 0.501, and the threshold was about 0.498. Treat
`--novelty-quantile` as a corpus-specific setting and check new clusters with
`audit-tree`.

## Recovering from irreversible pruning

In the paper's traversal, a branch pruned by a vague or misleading description
is never revisited. The opt-in `recover` setting adds one bounded second chance:

```
python3 main.py demo --level-k 1 --recover 1 --recover-below 0.5
python3 main.py eval --mode navigate --recover 2
```

```python
config = retrieval_config(k=4, r=10, m=5, recover=2, recover_below=0.5)
```

After the normal descent, if the best returnable score is below `recover_below`,
or nothing was returned, the `recover` highest-scoring pruned branches from any
level are re-opened and descended once. Their P(Yes) scores are already known, so
no request re-scores them. Branches pruned at the same level share one request,
and each continues with its own level's budget. The trace records a `recovery`
stage (best score, threshold, re-opened ids), and stages run during recovery
are marked `"recovery": true`.

Cost is zero when the first pass is confident and at most a few extra binary
requests otherwise. It recovers only when the decision model's own leaf scores
show the first pass failed. A branch whose kept sibling yielded a plausible but
wrong passage above the threshold stays pruned. `recover=0`, the default,
preserves the strict never-expand-pruned behaviour.

Live check on the 28 labeled taxonomy rooms (`eval --mode navigate`, Jev, with
and without `--recover 2`): micro-F1 was 0.452 in both runs, with identical
predictions. Recovery added 11 requests (102 -> 113, about $0.0002 estimated).
It triggered in 6 rooms. All 6 were true negatives (negated or benign phrases such
as "No private show tonight." or "Leather bookbinding workshop."), and the
re-opened branches stayed below threshold, so no false positives were added.
None of the 7 missed gold labels triggered it, because the first pass had already
returned something scoring at least 0.5. Recovery targets that other failure,
where weak final evidence follows a misleading description. This benchmark has
no such case, so it is a cost and safety check, not evidence of a quality gain.
A document/passage corpus with distractor titles would test it properly.

## Grounded taxonomy group descriptions

Taxonomy group nodes used to show only their label and path, for example
`Broadcast Mode — Performance Format > Broadcast Mode`. Groups have no keywords
of their own, so the decision model could not tell that "Private show tonight."
belongs under that branch. It scored the branch below 0.3 and pruned it, and the
navigator never reached `private_show`. Internal nodes now list the concepts they
contain, nested one level deep and capped at `MAX_COVERED = 24` labels:

```
Performance Format — Performance Format; covers: Broadcast Mode (Public Live,
Private Show, Group Show), Interaction (Interactive Show, Request Show, Goal Show)
```

Only labels from the taxonomy itself are added: no gold labels, and nothing
generated by a model. Use `build_tree(..., max_covered=0)` for the previous
descriptions.

Live `eval --mode navigate` on the 28 test rooms (Jev, same settings), before → after:

| metric | before | after |
|---|---|---|
| micro precision | 0.328 | 0.511 |
| micro recall | 0.731 | 0.885 |
| micro-F1 | 0.452 | 0.648 |
| macro-F1 | 0.333 | 0.456 |
| exact match | 0.321 | 0.500 |
| Hit@1 / MRR | 0.778 | 0.944 |
| false positives / negatives | 39 / 7 | 22 / 3 |
| requests | 102 | 97 |

All four rooms with a gold `private_show` now get it, including the full-width
Unicode one. Several false positives on the `participation` and
`audience_description` branches disappeared. New errors include `leather` for
"Leather bookbinding workshop." and `unrelated` for a negated lingerie room.
This is one run on a 28-room benchmark with no separate tuning split, so read
it as strong directional evidence, not a precise effect size.

Full `eval --mode all` with grounded descriptions (micro-F1, before → after):
navigate 0.452 → 0.648, navigate without choice 0.452 → 0.648, flat 0.571 →
0.600, separate 0.240 → 0.253. The keyword-tree runs (0.481 and 0.407) don't use
taxonomy descriptions and were unchanged. The plain keyword-matching baseline
(0.679) still scores slightly above navigate on this small benchmark.

Still open: for "BDSM themed room." the group `bdsm` scores 0.95, but because
its children pass 0.5, the most-specific-wins rule returns the children instead.
An offline simulation on the same scores tried preferring a child only when it
is within a margin of its parent's score. Margins of 0.1–0.2 gave micro-F1 0.687,
but margins of 0 and 0.3 were worse, and nearly all the gain came from that one
room. Without a held-out split this would be tuning on the test set, so the rule
is not implemented.

## Trees from corpora that already have structure

Many corpora don't need clustering, because their hierarchy already exists. It
sits above the document in folders, URL paths or metadata, and inside the
document in HTML or Markdown headings. [structured_corpus.py](structured_corpus.py)
recovers that hierarchy as a `Node` tree (folder → document → section →
passage), with no clustering and no model calls:

```
python3 main.py ask "Who is the main character in Christopher Nolan's film from the year 2000?" \
    --docs examples/nolan_site --top-r 3 --choice-top 3 [--show-tree] [--fake]
```

`--docs` accepts `.md`, `.html`, `.txt` and `.json` files or directories. Put
the question before `--docs`.

- **Above the document.** A directory's relative folders, a URL path (with its
  host), or a `path`/`segments` field in JSON become folder levels. A prefix
  that every document shares is dropped, and single-child folder chains are
  merged, so no level spends a judgment on a choice that isn't a choice.
- **Inside the document.**
  - Markdown: ATX and setext headings; fenced code is never read as headings.
  - HTML: `h1`–`h6`; text from block elements. `nav`, `header`, `footer`,
    `aside`, `script`, `style` and `form` are skipped.
  - In both, a single H1 or `<title>` becomes the document title, not a section.
  - Plain text: layout heuristics. A short line set off by blank lines and not
    ending in sentence punctuation is a heading; numbered headings (`1.`,
    `1.2`) nest by their depth. A heading on the first line becomes the title,
    otherwise the file name is used.
- **Granularity.** Paragraphs are packed into passages of at most
  `--max-passage-chars` (default 700): short paragraphs are merged, and long
  ones are split at sentence boundaries. Sections that are empty are dropped,
  heading-only wrappers are folded into their only child, and a section
  holding a single passage becomes that passage.
- **Judgeable descriptions.** A document or section shows its heading path, its
  first sentence and the headings it contains. For example: `Memento (film):
  Memento is a 2000 psychological thriller …; covers: Plot, Production`. A
  folder lists its documents. Passages are prefixed with their heading path, so
  a passage like "He relies on notes…" still carries `Memento (film) > Plot`.
- **Visible fragility.** Every non-passage node records `structure_source`:
  `path`, `html`, `markdown`, `layout` or `none`. `structure_report` counts
  these, and `ask` warns when any structure comes from plain-text layout
  heuristics (`layout_headings`). It also warns about long documents with no
  recovered sections (`flat_long_document`), whose passages all land on one
  wide level.

Live check on the three-file example site (Markdown, HTML and plain text in
`films/` and `people/`): 5 requests, about $0.0001. `Memento (film) > Plot`
ranked first (P(Yes) 0.97, choice 0.98). The lexically similar `Gladiator (2000
film) > Plot` scored 0.06. This is a smoke test on a toy corpus, not a
retrieval benchmark.

Limits: heading recovery is heuristic. Plain-text layout is the most brittle,
and HTML that marks headings with styled `div`s instead of `h1`–`h6` has no
sections. PDFs and other binary formats must be converted to text first. For
corpora with no structure at all, use the clustering path (`build-tree`).

## Calibrating tag thresholds offline

The tag threshold (0.5) and the parent/child rule act only after navigation:
they choose which already-judged units to report. Changing them never changes
which nodes the decision model judges, so they can be refit from the P(Yes)
scores recorded in an `eval` report, with no API calls:

```
python3 main.py eval --mode all                          # or any run that writes per-room traces
python3 main.py calibrate --report out/report.json --run decisionrag-navigate --out out/calibration.json
python3 main.py eval --mode navigate --calibration out/calibration.json
python3 main.py tag "Private show tonight." --calibration out/calibration.json
```

`calibrate` searches tag thresholds 0.5–0.9 together with `specificity_margin`
values (none, 0.1, 0.2 or 0.3). Ties go to the defaults. It prints three scores:
the defaults, the chosen setting on the same rooms (optimistic), and
**leave-one-out** cross-validation. In each cross-validation fold the setting is
chosen on the other rooms and scored on the held-out one. It also prints how
often each setting was chosen across folds, which shows how stable the choice is.

`specificity_margin` (also `NavigationConfig(specificity_margin=m)`) relaxes
"the most specific eligible unit wins." With a margin `m`, a child hides its
parent only if it scores within `m` of the parent. A child scoring more than `m`
below an eligible parent counts as inherited and is dropped: for example,
`bondage` 0.65 under `bdsm` 0.95 for "BDSM themed room." The default, `None`,
keeps the previous rule.

A calibration is applied only to taxonomy runs. In `eval --mode all`, the
keyword-tree runs keep their defaults, because their units are different.

Results on the 28 labeled rooms (scores from the grounded-description `eval
--mode all` run, micro-F1):

| run | default 0.5 | leave-one-out | chosen | live with `--calibration` |
|---|---|---|---|---|
| navigate | 0.648 (FP 22) | **0.750** | 0.7, no margin (26 of 28 folds) | 0.821 (FP 7, FN 3), 90 requests instead of 97 |
| flat | 0.600 (FP 30) | **0.898** | 0.9, no margin (28 of 28 folds) | 0.898 (FP 1, FN 4), 34 requests instead of 42 |

The live calibrated runs reproduce the offline in-sample numbers exactly, which
confirms that calibration and tagging share one rule (`navigate.eligible_units`).
Fewer reported units also means smaller choice shortlists, which is why fewer
requests are needed.

How to read these numbers:
- **Leave-one-out is the estimate to quote.** The live rows are in-sample: they
  use thresholds fitted to these same rooms.
- **All of it comes from one 28-room benchmark.** Leave-one-out reduces, but
  doesn't remove, the optimism of choosing settings on the evaluation set.
  Collect new labeled rooms before adopting a calibration as a default.
- **Defaults are unchanged**, and no calibration file is committed.
- **Flat mode separates better here.** It judges all 50 units in one context,
  and its scores separate cleanly at 0.9. That is an observation about this
  taxonomy size, not a general ranking of the modes.
- **Calibrations go stale.** Refit when the judge version, question wording or
  tree descriptions change.

## Concurrent evaluation

Rooms are independent, so `eval` now evaluates them concurrently. `--workers N`
sets the number (default 4; `--workers 1` runs sequentially). Each room uses
its own `fork()` of the judge, which shares the cached transport and settings
but keeps its own usage counters, so per-room costs stay exact. Afterwards each
fork is folded back with `absorb()`, so run totals, `models_seen` and the
FakeJudge call log match a sequential run. Rows keep benchmark order. A room
that fails still has its requests counted, and its error stops the run as before.

Live measurement, `navigate` mode, 28 rooms, an empty cache each time so every
request went to the API (98 requests, about $0.003 per run):

| workers | wall-clock |
|---|---|
| 1 | 10.6–11.4 s |
| 4 | 3.5 s (about 3.3× faster) |

Request counts, total cost and the sum of per-room costs were identical in both.
Concurrency multiplies with the judge's own per-request workers (8) and, in
`separate` mode, its per-unit workers (8). Lower `--workers` if the provider
returns 429s; retries already back off.

**Jev responses vary across fresh calls.** Two sequential runs, each with an
empty cache, gave micro-F1 0.657 and 0.648, and identical predictions in 25 of
28 rooms. Individual P(Yes) values moved by about 0.01–0.04. For example,
`audience_engagement` scored 0.52 in one run and fell below 0.5 in the other.
So concurrency does not change results, but any single uncached run carries
this noise. Cached reruns are deterministic, because the first response is
reused. Read single-run differences of about 0.01 micro-F1 as noise. The
grounded-description gain (0.452 → 0.648) is far outside that range. The
calibration numbers reproduced exactly only because the live check was served
from the same cached scores.
