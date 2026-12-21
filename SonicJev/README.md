# SonicJev Notebooks

这组 Notebook 讲解 [orca-zhang/SonicJev](https://github.com/orca-zhang/SonicJev) 的 `scripts/` 目录。SonicJev 把 `Cloudflare/clef-2`（57B）的决策分布蒸馏到 Qwen3.5（0.8B–27B），推理时只做一次前向，再用 24 行线性读出头给选项打分，不生成 token。

上游代码固定在 [`upstream/`](upstream/)（commit `f96ba45`，Apache-2.0，见 [`upstream/LICENSE`](upstream/LICENSE)），目录结构与原仓库一致，脚本可以直接在原位运行。

| Notebook | 上游来源 | 内容 |
| --- | --- | --- |
| [01_概览与SDK推理](01_概览与SDK推理.ipynb) | `sdk/python/sonicjev.py`、`eval/eval.json` | 提示词格式、读出头数学、noul / choice / score、>8 选项淘汰赛 |
| [02_联合蒸馏数据集](02_联合蒸馏数据集.ipynb) | `colab_sonicjev_v2.py`（数据） | 3,300 条联合数据、训练与推理模板一致性、与评测集的重叠、clef-2 教师请求 |
| [03_蒸馏训练](03_蒸馏训练.ipynb) | `colab_sonicjev_v2.py`（训练） | LoRA + 读出头、槽位随机化、KL + CE、样本混合、CPU 微型模型跑通训练循环 |
| [04_SLIM-Q混合精度量化](04_SLIM-Q混合精度量化.ipynb) | `auto_quant_plan.py`、`colab_v2_quant_eval_pub.py`（量化） | 架构先验、背包贪心、imatrix 读取问题与修补、量化流水线 |
| [05_四项评测与发布](05_四项评测与发布.ipynb) | `colab_v2_quant_eval_pub.py`（评测 / 发布） | 四个留出集、置信区间、bf16 与 GGUF 路径的差别、发布清单 |
| [06_十项决策基准与多语言](06_十项决策基准与多语言.ipynb) | `eval_10_benchmarks.py`、`eval_multilingual.py` | 10 个基准到 noul / choice 的映射、淘汰赛成本、SIB-200 20 种语言 |
| [07_延迟与吞吐对比](07_延迟与吞吐对比.ipynb) | `bench_head_to_head.py`、`bench_sonicjev_vs_valen.py` | 端到端 p50 测法、SDK 读出开销、`llama-bench` 解析 |

## 运行

```bash
pip install -r upstream/requirements.txt matplotlib
jupyter lab 01_概览与SDK推理.ipynb
```

所有 Notebook 默认在 CPU 上离线运行完毕，不下载模型、不调用付费 API。需要真实结果时用环境变量打开对应部分：

| 变量 | 作用 |
| --- | --- |
| `SONICJEV_RUN_MODE` | `auto`（默认）/ `live` / `offline`。`live` 需要 `llama-server` 与 GGUF |
| `LLAMA_SERVER` | `llama-server` 路径（不在 PATH 上时） |
| `SONICJEV_GGUF`、`SONICJEV_READOUT` | 本地 GGUF 与 `tool-route.json` |
| `SONICJEV_DOWNLOAD=1`、`SONICJEV_SIZE` | 从 Hugging Face 下载 `orca-zhang/SonicJev-<size>` |
| `SONICJEV_FETCH_DATA=1`、`SONICJEV_N` | 拉取 HF 数据集构造真实评测 / 训练数据 |
| `SONICJEV_CALL_TEACHER=1` + `CF_ACCOUNT_ID`、`CF_API_TOKEN` | 调用 clef-2 教师（02） |
| `SONICJEV_TRAIN=1` | 运行上游完整训练（03，需要 CUDA） |
| `SONICJEV_QUANT=1` + `LLAMA_CPP_DIR`、`SONICJEV_HF_MERGED` | 运行量化流水线（04） |
| `SONICJEV_HF_EVAL=1` | 用 transformers 加载 bf16 权重做四项评测（05） |
| `SONICJEV_BENCH_SIZES`、`LLAMA_BENCH`、`SONICJEV_BENCH_MODELS` | 延迟与吞吐实测（07） |

离线模式用 [`sonicjev_support.py`](sonicjev_support.py) 里的 `OfflineSonicJevClient`：它只把 `/embedding` 调用换成哈希生成的向量，SDK 其余代码照常执行。离线输出中的准确率都是随机水平，只用来检查流程。

## 读代码时发现的问题

每条都在对应 Notebook 里有可运行的复现。

1. **SDK 的 8 选项上限**（01）：超过 8 个选项走分组淘汰赛，默认 9 个路由标签也受影响；训练和上游发布时的评测都是 9 个选项一次打分。
2. **KL 项被选项数稀释**（03）：`F.kl_div(..., reduction="batchmean")` 作用在 1 维 logits 上，结果被除以 K，实际权重是 0.7/K。
3. **imatrix 未被规划器读到**（04）：当前 llama.cpp 写 `.in_sum2` / `.counts`，`auto_quant_plan.py` 只认 `.values`，敏感度信号被静默丢弃。
4. **0.8B / 9B 没有混合精度**（04）：目标 BPW 3.30 等于 `iq3_xs` 本身，规划为空。
5. **README 表 1 测的是 bf16 权重**（05），不是同一行列出的量化 GGUF；每项只有 11–20 条样本。
6. **长提示词右截断**（03）：超过长度上限时截掉的是末尾的决策位置。
7. 其它：`27b` 的模型 ID 写成 `Qwen3.8-27B`；规划文件名 `arq_plan.txt` 与发布清单 `slimq_plan.txt` 不一致；校准文本只含英文函数调用；教师对所有任务都用路由指令；设置 `HF_TOKEN` 时上游会上传到作者的 HF 仓库。
