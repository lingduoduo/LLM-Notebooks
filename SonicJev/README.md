# SonicJev Notebooks

These notebooks walk through the `scripts/` directory of [orca-zhang/SonicJev](https://github.com/orca-zhang/SonicJev). SonicJev distills the decision distributions of `Cloudflare/clef-2` (57B) into Qwen3.5 (0.8B–27B). At inference time it runs a single forward pass and scores the options with a 24-row linear readout head; it does not generate tokens.

The upstream code is pinned in [`upstream/`](upstream/) (commit `f96ba45`, Apache-2.0, see [`upstream/LICENSE`](upstream/LICENSE)). The directory layout matches the original repo, so the scripts run in place. Two files in it are **English translations**, not verbatim copies: `eval/eval.json` and the routing templates, keyword pools and guardrail sentences in `scripts/colab_sonicjev_v2.py` were Chinese upstream. The published checkpoints were trained and evaluated on the Chinese versions, so samples generated from this copy differ from theirs.

| Notebook | Upstream source | Contents |
| --- | --- | --- |
| [01_Overview_and_SDK_Inference](01_Overview_and_SDK_Inference.ipynb) | `sdk/python/sonicjev.py`, `eval/eval.json` | Prompt format, readout math, noul / choice / score, knockout rounds for more than 8 options |
| [02_Joint_Distillation_Dataset](02_Joint_Distillation_Dataset.ipynb) | `colab_sonicjev_v2.py` (data) | The 3,300-sample joint dataset, train/serve template consistency, overlap with the eval set, the clef-2 teacher request |
| [03_Distillation_Training](03_Distillation_Training.ipynb) | `colab_sonicjev_v2.py` (training) | LoRA + readout head, slot randomization, KL + CE, sample mixing, the training loop run end to end on a tiny CPU model |
| [04_SLIM-Q_Mixed_Precision_Quantization](04_SLIM-Q_Mixed_Precision_Quantization.ipynb) | `auto_quant_plan.py`, `colab_v2_quant_eval_pub.py` (quantization) | Architecture priors, greedy knapsack, the imatrix loading problem and a fix, the quantization pipeline |
| [05_Held-out_Eval_and_Publishing](05_Held-out_Eval_and_Publishing.ipynb) | `colab_v2_quant_eval_pub.py` (eval / publish) | The four held-out suites, confidence intervals, bf16 vs GGUF paths, the publish manifest |
| [06_Decision_Benchmarks_and_Multilingual](06_Decision_Benchmarks_and_Multilingual.ipynb) | `eval_10_benchmarks.py`, `eval_multilingual.py` | Mapping 10 benchmarks to noul / choice, knockout cost, SIB-200 across 20 languages |
| [07_Latency_and_Throughput](07_Latency_and_Throughput.ipynb) | `bench_head_to_head.py`, `bench_sonicjev_vs_valen.py` | How end-to-end p50 is measured, SDK readout overhead, parsing `llama-bench` output |

## Running

```bash
pip install -r upstream/requirements.txt matplotlib
jupyter lab 01_Overview_and_SDK_Inference.ipynb
```

By default every notebook runs to completion offline on CPU: no model downloads, no paid API calls. Turn on the parts that need real models or data with environment variables:

| Variable | Effect |
| --- | --- |
| `SONICJEV_RUN_MODE` | `auto` (default) / `live` / `offline`. `live` needs `llama-server` and a GGUF |
| `LLAMA_SERVER` | Path to `llama-server` (if it is not on PATH) |
| `SONICJEV_GGUF`, `SONICJEV_READOUT` | Local GGUF and `tool-route.json` |
| `SONICJEV_DOWNLOAD=1`, `SONICJEV_SIZE` | Download `orca-zhang/SonicJev-<size>` from Hugging Face |
| `SONICJEV_FETCH_DATA=1`, `SONICJEV_N` | Pull Hugging Face datasets to build the real eval / training data |
| `SONICJEV_CALL_TEACHER=1` + `CF_ACCOUNT_ID`, `CF_API_TOKEN` | Call the clef-2 teacher (02) |
| `SONICJEV_TRAIN=1` | Run the full upstream training (03, needs CUDA) |
| `SONICJEV_QUANT=1` + `LLAMA_CPP_DIR`, `SONICJEV_HF_MERGED` | Run the quantization pipeline (04) |
| `SONICJEV_HF_EVAL=1` | Run the four-suite eval on bf16 weights with transformers (05) |
| `SONICJEV_BENCH_SIZES`, `LLAMA_BENCH`, `SONICJEV_BENCH_MODELS` | Measure latency and throughput (07) |

Offline mode uses `OfflineSonicJevClient` from [`sonicjev_support.py`](sonicjev_support.py). It replaces only the `/embedding` call with hash-seeded vectors; the rest of the SDK runs unchanged. Accuracy in offline output is chance-level and only checks that the pipeline runs.

## Issues found while reading the code

Each one has a runnable reproduction in the notebook named in brackets.

1. **The SDK's 8-option limit** (01): more than 8 options go through grouped knockout rounds, and the default 9 routing labels are affected. Training and the upstream release eval both score all 9 options at once.
2. **The KL term is diluted by the option count** (03): `F.kl_div(..., reduction="batchmean")` on 1-D logits divides the result by K, so the effective weight is 0.7/K.
3. **The planner never reads the imatrix** (04): current llama.cpp writes `.in_sum2` / `.counts`, while `auto_quant_plan.py` only looks for `.values`, so the sensitivity signal is silently dropped.
4. **No mixed precision for 0.8B / 9B** (04): the target of 3.30 bits per weight equals `iq3_xs` itself, so the plan is empty.
5. **README table 1 measures bf16 weights** (05), not the quantized GGUF listed on the same row, and each figure rests on only 11–20 samples.
6. **Long prompts are truncated from the right** (03): past the length limit, the decision position at the end of the prompt is cut off.
7. Other: the `27b` model ID is written `Qwen3.8-27B`; the plan file is saved as `arq_plan.txt` but published as `slimq_plan.txt`; the calibration text contains only English function-calling samples; the teacher is given the routing instruction for every task; with `HF_TOKEN` set, upstream uploads to the author's Hugging Face repos.
