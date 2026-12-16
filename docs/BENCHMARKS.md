# Qwen4 benchmarks on one DGX Spark

[Setup](../README.md) · [Configuration](CONFIGURATION.md) · [Experiment log](OPTIMIZATION_LOG.md) · [Earlier interactive report](context-benchmark.html)

## Stock Qwen4 and AEON4

Rerun on 15 December 2026. One uninterrupted session per checkpoint on the same 23-patch image (`sha256:a21182ff…`, `tf.patches=3323f51f9188`). Both ran `PRESET=coding` with four 512K slots, a 12 GiB prompt cache cap, FP8 KV, BF16 embeddings and four MTP drafts.

| Test | Qwen4 FP8 | AEON4 Liberated FP8 |
|---|---:|---:|
| Tool Eval Hard, 104 scenarios | 91/100 (190/208) | 86/100 (179/208) |
| Tool safety warnings | 1 | 5 |
| SixCat strict | 77.50% (93/120) | 65.83% (79/120) |
| Chronos 0.8.0, rubric 3.4 | 84/100 (181/216) | 76/100 (164/216) |
| Chronos integrity violations | 0 | 4 |
| Chronos truncations | 4 | 1 |
| Chronos median decode | 47.5 tok/s | 37.4 tok/s |
| Local Coding Eval Core 6 | 4/6 tasks | 3/6 tasks |
| Session duration | 1 h 54 min | 2 h 10 min |

Both models solved the DAG scheduler, RBAC query and data grid. Qwen4 also passed all ten ledger API tests. AEON4 passed nine. Both missed one optimistic store test. Qwen4 passed two of six cron parser tests and AEON4 passed none. That gives 33/38 and 30/38 tests respectively. The [original release run](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/v1.6.0/docs/BENCHMARKS.md) recorded four tasks for each model, so the one-task gap varied between sessions.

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

## Long context

On 15–16 December 2026, we ran [Ivan Fioravanti’s LLM Context Benchmarks](https://github.com/ivanfioravanti/llm_context_benchmarks/tree/af6d8a42488bbc7686e34b7fb37b609a7e403b65) on stock Qwen4, one GB10 and the v1.6.0 image. Each fresh start processed ten prose and ten code prompts in the same order, one request at a time. The preset order was default, coding, coding, default. Both provided four 524,288-token slots and four MTP drafts. The prompt cache cap was 36 GiB for default and 12 GiB for coding. Thinking was off throughout.

Each row shows medians from two runs of each preset. Prefill counts uncached prompt tokens per second. Decode counts the 127 tokens after the first, divided by server decode time. First-token time is measured at the client. Prompt tokens include the shared prefix. Values read **default → coding**.

| Input | Prompt tokens | Prefill tok/s | First token, s | Decode tok/s |
|---|---:|---:|---:|---:|
| Prose | 65,225 | 4,783 → 4,968 | 13.67 → 13.17 | 64.7 → 64.8 |
| Code | 69,898 | 4,777 → 4,976 | 14.66 → 14.10 | 116.4 → 118.0 |
| Prose | 129,223 | 4,688 → 4,886 | 27.63 → 26.53 | 56.1 → 56.1 |
| Code | 123,740 | 4,737 → 4,905 | 26.19 → 25.32 | 75.4 → 75.4 |
| Prose | 260,595 | 4,429 → 4,643 | 59.00 → 56.27 | 71.4 → 71.6 |
| Code | 248,310 | 4,411 → 4,665 | 56.45 → 53.38 | 90.4 → 89.8 |

All 80 responses reached 128 tokens. Text, token IDs and draft counts matched across all four runs for each prompt. At most 15 prompt tokens came from cache. On the longest prompts, the coding preset returned the first token sooner in both orders. It saved 3.72 s and 2.42 s for code, and 3.02 s and 2.44 s for prose.

The runs compare whole presets. Cache sizes changed too, so the timings cannot isolate the effect of the MTP setting. With two samples per preset and prompt, small differences can be run-to-run variation.

[All 80 requests, including hashes and timings](context-v1.6.0.csv) · [Coding preset chart](context-v1.6.0.png)

## One and four streams

On 16 December we ran the same 20 [LLM Context Benchmarks](https://github.com/ivanfioravanti/llm_context_benchmarks/tree/af6d8a42488bbc7686e34b7fb37b609a7e403b65) inputs with stock Qwen4 and opt-in AEON4. Both used `PRESET=coding`. Each checkpoint ran three times at each width. Four independent clients sent the same input together with separate cache salts. All 600 measured requests produced 128 greedy tokens with thinking off and zero cached tokens. Generated token IDs matched across widths and repetitions within each checkpoint. Speculative decoding counts varied for 13 of 40 model–prompt pairs.

The table shows medians on the shortest and longest inputs. **1× decode** and **4× each** give output tokens per second per stream after the first token. **4× total** counts all 512 output tokens divided by elapsed time from the first request to the last completion, including prefill. **4× first token** is the median client wait.

| Model | Input | Prompt tokens | 1× decode | 4× each | 4× total | 4× first token |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | Prose | 514 | 92.4 | 51.6 | 162.93 | 0.62 s |
| AEON4 | Prose | 514 | 68.6 | 39.8 | 132.21 | 0.62 s |
| Qwen4 | Code | 561 | 76.6 | 44.1 | 141.52 | 0.66 s |
| AEON4 | Code | 561 | 72.2 | 41.3 | 134.92 | 0.66 s |
| Qwen4 | Prose | 260,595 | 72.0 | 19.4 | 2.17 | 167.56 s |
| AEON4 | Prose | 260,595 | 53.9 | 14.0 | 2.15 | 168.23 s |
| Qwen4 | Code | 248,310 | 90.5 | 23.0 | 2.31 | 156.86 s |
| AEON4 | Code | 248,310 | 73.1 | 19.3 | 2.29 | 159.97 s |

The server handled four active requests at once in every four-stream batch. At the 32K code target and at every larger target for either corpus, the four output streams never all overlapped. The CSV leaves combined decode blank for these prompts. For all others, generation overlapped in all three trials. Combined decode counts 508 tokens over the interval from the first visible output to the last completion. This includes time spent waiting for slower streams to start generating. GPU thermal limits occurred during sustained load. Treat small differences cautiously.

[All ten sizes, medians and ranges](streams-v1.6.0.csv) · [240 individual batches](stream-trials-v1.6.0.csv)

The [preset comparison](#long-context) above uses a different run order, two observations per input and up to 15 cached tokens. Use this section for checkpoint and concurrency comparisons.

## Coding preset

### Earlier experiments

The [earlier comparison across 45 fresh starts](OPTIMIZATION_LOG.md#2026-12-14--matched-preset-timing-on-45-fresh-starts) used stock Qwen4, 22 patches and thinking disabled. For fresh 63K prompts, coding returned the first token 0.39 seconds sooner and improved prefill throughput by 2.76%. Decode stayed within normal variation.

Open [the context report](context-benchmark.html) locally to explore 0.5K to 256K tokens. The earlier [80-request sweep](OPTIMIZATION_LOG.md#2026-12-14--llm-context-benchmarks-from-05k-to-256k) used Ivan Fioravanti’s LLM Context Benchmarks. At 256K, coding returned the first token 2.37 seconds earlier for prose and 2.26 seconds earlier for code. Decode moved in opposite directions. The presets used different cache caps.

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
