# Qwen4 benchmarks on one DGX Spark

[Setup](../README.md) · [Configuration](CONFIGURATION.md) · [Experiment log](OPTIMIZATION_LOG.md) · [Interactive context report](context-benchmark.html)

## Stock Qwen4 and AEON4

One uninterrupted session per checkpoint on the same 23-patch image (`sha256:a21182ff…`, `tf.patches=3323f51f9188`). Both ran `PRESET=coding` with four 512K slots, a 12 GiB prompt cache cap, FP8 KV, BF16 embeddings and four MTP drafts.

| Test | Qwen4 FP8 | AEON4 Liberated FP8 |
|---|---:|---:|
| Tool Eval Hard, 104 scenarios | 91/100 (190/208) | 86/100 (179/208) |
| Tool safety warnings | 1 | 5 |
| SixCat strict | 77.50% (93/120) | 65.83% (79/120) |
| Chronos 0.8.0, rubric 3.4 | 84/100 (181/216) | 76/100 (164/216) |
| Chronos integrity violations | 0 | 4 |
| Chronos truncations | 4 | 1 |
| Chronos median decode | 47.2 tok/s | 37.4 tok/s |
| Local Coding Eval Core 6 | 4/6 tasks | 4/6 tasks |
| Session duration | 1 h 54 min | 2 h 09 min |

Both models solved the same four coding tasks. The harness reported 31/34 assertions for Qwen4 and 36/38 for AEON4. The cron parser accounted for the differing totals (0/2 and 5/6), so compare fully solved tasks.

| SixCat category, 20 questions each | Qwen4 | AEON4 |
|---|---:|---:|
| Knowledge | 70% | 60% |
| Math | 95% | 90% |
| Truth | 65% | 35% |
| Instructions | 70% | 55% |
| Code | 80% | 70% |
| Tools | 85% | 85% |

Both models triggered the Tool Eval warning on TC-92. AEON4 also triggered TC-51, TC-74, TC-91 and TC-98. SixCat Tools uses a different test.

Both sessions passed exactness checks before and after the suites, with no logged CUDA, out-of-memory or fatal errors. Patch `0023` changes graph teardown and reuse for [issue #2](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/issues/2). Two clean runs cannot establish long-term stability.

[Qwen4 validation](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/issues/2#issuecomment-7721230832) · [AEON4 results](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/pull/4)

## Coding preset

The [earlier comparison across 45 fresh starts](OPTIMIZATION_LOG.md#2026-12-14--matched-preset-timing-on-45-fresh-starts) used stock Qwen4, 22 patches and thinking disabled. For fresh 63K prompts, coding returned the first token 0.39 seconds sooner and improved prefill throughput by 2.76%. Decode stayed within normal variation.

Open [the context report](context-benchmark.html) locally to explore 0.5K to 256K tokens. The [80-request sweep](OPTIMIZATION_LOG.md#2026-12-14--llm-context-benchmarks-from-05k-to-256k) used Ivan Fioravanti’s LLM Context Benchmarks. At 256K, coding returned the first token 2.37 seconds earlier for prose and 2.26 seconds earlier for code. Decode moved in opposite directions. The presets used different cache caps.

| Earlier drafter comparison with regular prefill | MTP 4 | MTP 1 | DFlash2 7 | DFlash2 5 |
|---|---:|---:|---:|---:|
| Code, one stream (tok/s) | 76.94 | 56.31 | 62.62 | 62.82 |
| Code, four streams combined (tok/s) | 161.59 | 135.11 | 134.62 | 133.71 |
| Cold prefill, ~63K (tok/s) | 4,279 | 4,277 | 5,095 | 5,090 |

In a separate matched run, lean MTP prefill increased ~63K throughput from 4,275 to 4,403 tok/s. Greedy decode stayed within variation and strict SixCat held at 93/120. The DFlash2 five-proposal cap was an isolated test.

## Run a short comparison

From the repository root, use Python 3.10+ and an idle server on port 8888. Start with a fresh default session. The [capture tool](../tools/compare_presets.py) sends synthetic prompts and leaves the server configuration alone. The restart in this example replaces the running server.

```bash
python3 tools/compare_presets.py capture default.json --sizes 4 64
PRESET=coding ./start.sh restart
python3 tools/compare_presets.py capture coding.json --sizes 4 64
python3 tools/compare_presets.py compare default.json coding.json
```

Each size requests 64 greedy tokens with thinking off. Files store counts, settings, timings and hashes. Compare checks inputs and outputs before showing differences. For another pair, use new filenames and the same new `--seed` on both sides. Repeat in reverse order and compare two identical settings to estimate noise.

## Checks

Run these from the repository root on an idle server. Exactness compares serial, concurrent and draft-disabled outputs within one checkpoint.

```bash
python3 tools/exact.py
python3 tools/exact.py --pad 3k
python3 tools/bench_streams.py http://127.0.0.1:8888 --streams 1,2,4
python3 tools/needle.py spark 200k
python3 tools/prompt_reuse.py 30000 4 --other
```

The [coding evaluation wrapper](../tools/local_coding_eval.py) uses [MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval), pinned to `80e940c`. It defaults to Core 6 on ARM64. A real run downloads the harness and builds the Docker runner if needed.

```bash
python3 tools/local_coding_eval.py --dry-run
python3 tools/local_coding_eval.py --self-check --arm qwen4_default_high --reasoning-effort high
```

For older results and implementation details, see the [changelog](../CHANGELOG.md), [v1.3.0 benchmark chart](benchmarks-bf16-ngram.png) and [patch history](../patches).
