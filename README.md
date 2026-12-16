<h1 align="center">Qwen4-35B-A3B-FP8 on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://github.com/Haki0x">Haki0x</a>
  <br>
  <sub><b>Qwen4-35B-A3B-FP8 (`1207` MTP) + BF16 n-gram PLE</b> · 512K×4 / 1M×3 · patches <code>0001</code>–<code>0023</code> · <a href="https://huggingface.co/containers/devopsfortunato/qwen4-35b-a3b-spark-tensorfold">Shell-free Chainguard image</a></sub>
</p>

<p align="center">
  <a href="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml"><img src="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/latest"><img src="https://img.shields.io/github/v/release/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
  <a href="https://github.com/javierbits/repobeagle"><img src=".github/repobeagle.svg" alt="RepoBeagle by Javier (@javierbits)"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/Haki0x"><img src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face models"></a>
  <a href="https://ko-fi.com/haki0x"><img src="https://img.shields.io/badge/Ko--fi-Support%20my%20work-FF5E5B?style=for-the-badge&amp;logo=ko-fi&amp;logoColor=white" alt="Support my work on Ko-fi"></a>
  <a href="https://x.com/Haki0x"><img src="https://img.shields.io/badge/X-%40Haki0x-000000?style=for-the-badge&amp;logo=x&amp;logoColor=white" alt="Follow @Haki0x on X"></a>
</p>

<p align="center">
  <a href="https://alfonsofortunato.com/"><img src="https://img.shields.io/badge/Website-alfonsofortunato.com-111111?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Website of Alfonso Fortunato"></a>
  <a href="mailto:fortunato.alfonso@proton.me"><img src="https://img.shields.io/badge/Email-fortunato.alfonso%40proton.me-6D4AFF?style=for-the-badge&amp;logo=protonmail&amp;logoColor=white" alt="Email Alfonso Fortunato"></a>
</p>

<p align="center">
  <img src=".github/hero.webp" width="100%" alt="Qwen4-35B-A3B-FP8 with TensorFold on a single NVIDIA DGX Spark">
</p>

Serve [**Qwen4-35B-A3B-FP8**](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on **one DGX Spark** with four 512K sessions, built-in speculative decoding and an optional 1M context.

- **API** · OpenAI-compatible chat, tool calls, structured output and Anthropic Messages at `/v1/messages`.
- **Engine** · [TensorFold](https://github.com/ashhart/TensorFold) by [Ash Hart](https://github.com/ashhart) and contributors, pinned to [`3d0b1b5`](https://github.com/ashhart/TensorFold/commit/3d0b1b5043a04b595c9ec5241af0f731054613df) with [23 patches](patches/) for GB10. [@Shalsur](https://github.com/Shalsur) reported the [CUDA graph crash](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/issues/2).
- **Models** · The Qwen team authored the default model. [AEON-7](https://github.com/AEON-7) authored the optional [AEON4 Liberated FP8 checkpoint](https://huggingface.co/AEON-7/AEON4-35B-A3B-LIBERATED-FP8).
- **Recipe** · [MiaAI-Lab](https://github.com/MiaAI-Lab) authored the [Spark recipes](CREDITS.md#recipe) adapted here. NVIDIA supplies the [build image](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch).

[Quick start](#quick-start) · [Performance](#performance) · [Settings](#main-settings) · [Presets](#presets) · [Benchmarks](docs/BENCHMARKS.md) · [Releases](CHANGELOG.md)

---

## Performance

With `PRESET=coding` on one DGX Spark, Qwen4 generated **79.4 tok/s** for one client and **268.4 tok/s total** for four on short code prompts. Both rates include prompt processing.

[![Qwen4 v1.6.0 on one DGX Spark. Four clients reached 240.2 tok/s for prose and 268.4 for code. Tool Eval Hard scored 91/100, SixCat 77.5%, Chronos 84/100 and Core 6 passed 33 of 38 tests.](docs/benchmarks-v1.6.0.png)](docs/benchmarks-v1.6.0.png)

**Long context** · One client, cold prompts, median of three runs with 128 greedy output tokens and thinking off.

| Input | Prefill | First token | Decode |
|---|---:|---:|---:|
| Code · 248,310 tokens | 4,614 tok/s | 53.93 s | 90.5 tok/s |
| Prose · 260,595 tokens | 4,576 tok/s | 57.01 s | 72.0 tok/s |

[LLM Context Benchmarks](https://github.com/ivanfioravanti/llm_context_benchmarks/tree/af6d8a42488bbc7686e34b7fb37b609a7e403b65) by [Ivan Fioravanti](https://github.com/ivanfioravanti) · [1 and 4 streams](docs/BENCHMARKS.md#one-and-four-streams) · [Coding vs default](docs/BENCHMARKS.md#long-context) · [Quality results](docs/BENCHMARKS.md#stock-qwen4-and-aeon4) · [Release post on X](https://x.com/Haki0x/status/2133202461221351774)

---

## Requirements

- **Hardware** · ARM64 GB10 with 128 GB of unified memory.
- **Software** · Docker with GPU access, NVIDIA Container Toolkit, Git, curl and Python 3.10+.
- **Disk** · Allow 100 GiB for stock weights and BF16 embeddings, plus 40 GB for a local Docker build.

---

## Quick Start

Run on the Spark. The first launch builds the image, downloads and verifies the weights, then sends a test request. Wait for **LIVE**.

```bash
git clone --depth 1 --branch v1.6.0 https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git qwen4
cd qwen4
cp -n .env.example .env
./start.sh
```

The example binds to localhost. [Connect from another machine](docs/CONFIGURATION.md#connect-from-another-machine) with an SSH tunnel.

```bash
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Write a Python binary search."}],"chat_template_kwargs":{"enable_thinking":false}}'
```

Choose one command below. Wait for active requests to finish before restarting or stopping.

```bash
docker logs -f qwen4-35b-a3b-tf    # Follow startup
PRESET=coding ./start.sh restart    # Try the coding preset
./start.sh restart                  # Apply .env
./stop.sh                           # Keep the downloaded weights
```

---

## Main Settings

Copy [`.env.example`](.env.example) to `.env` for persistent settings. Shell values override the file for one launch. Explicit settings override preset defaults.

| Setting | Default | Description |
| --- | --- | --- |
| **`PRESET`** | `default` | Choose a [context and cache profile](#presets). |
| **`LIBERATED`** | `0` | Set `1` for [AEON4 Liberated](docs/CONFIGURATION.md#aeon4-liberated). Install NumPy, allow 82 GiB and leave `MODEL_DIR` unset when switching. |
| `BF16_NGRAM` | `1` | Set `0` before the first stock download to save 38.4 GiB with FP8 embeddings. |
| `CONTEXT` | `524288` | Tokens per slot, including the reply. Maximum 1,048,576. |
| `PARALLEL` | `4` | Concurrent requests. Reduce this to free memory. |
| `KV_DTYPE` | `fp8` | Use `bf16` with fewer slots if needed. |
| `PROMPT_CACHE_GIB` | `36` | Cap for reusable prompt prefixes. Actual capacity depends on free memory. |
| `DRAFTS`, `DRAFTER` | `1`, `mtp` | Built-in MTP proposes four tokens per step. Set `DRAFTS=0` to disable it or `DRAFTER=dflash2` for a separate drafter. |
| `QWEN4_PREFILL_MTP_LEAN` | `0` | The coding preset sets `1` with MTP to skip work during prompt processing. |
| `THINKING`, `THINKING_GOVERNOR` | `1`, `0` | `THINKING=0` gives direct answers. The coding preset uses `auto` for an 8K, 16K or 24K thinking budget. |
| `MAX_TOKENS` | `32768` | Default reply limit, including thinking. |
| `HOST`, `PORT` | `0.0.0.0`, `8888` | The example sets `HOST=127.0.0.1` for local access. |

### Presets

| Preset | Context per slot | Slots | Cache cap | Use case |
| --- | ---: | ---: | ---: | --- |
| `default` or `512k` | 512K | 4 | 36 GiB | Revisiting long conversations |
| `coding` | 512K | 4 | 12 GiB | Fresh code prompts and adaptive thinking |
| `1m-2x` | 1M | 2 | 36 GiB | Two long sessions with more prefix reuse |
| `1m-3x` | 1M | 3 | 12 GiB | Three long sessions at once |

[All settings and examples](docs/CONFIGURATION.md) · [Run the benchmarks](docs/BENCHMARKS.md#checks)

---

## Troubleshooting

- **Download interrupted** · Run `./start.sh` again to resume.
- **Low memory** · Close other GPU workloads and try `PARALLEL=2 ./start.sh`.
- **Wrong model ID** · Check `/v1/models` after switching checkpoints.
- **Reply cut off** · Increase `max_tokens` or turn off thinking for that request as in the [chat example](#quick-start).

---

## Repository Layout

```text
start.sh, stop.sh       Start, restart and stop the server
.env.example            Local API and preset settings
scripts/config.sh       Defaults, model revisions and build pins
scripts/prepare.sh      Weight verification and Docker build
patches/                TensorFold changes for this recipe
tools/                  Speed, exactness, recall and coding checks
docs/                   Configuration, benchmarks and experiment log
```

---

## License & Credits

Recipe scripts and patches use [Apache 2.0](LICENSE). See [NOTICE](NOTICE) and [Credits](CREDITS.md) for upstream authors and licenses.
