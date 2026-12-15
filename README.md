<h1 align="center">Qwen4-35B-A3B-FP8 on one DGX Spark with TensorFold</h1>

<p align="center"><a href="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml"><img src="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/latest"><img src="https://img.shields.io/github/v/release/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
</p>

Run [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) with [TensorFold](https://github.com/ashhart/TensorFold) on a single NVIDIA GB10. The default gives you four 512K context windows, embedded speculative decoding and an OpenAI-compatible API. You can also use tools, structured output and the Messages API at `/v1/messages`.

**On `main`** · Stock Qwen4 is the default. Set `LIBERATED=1` to load [AEON4 Liberated FP8](https://huggingface.co/AEON-7/AEON4-35B-A3B-LIBERATED-FP8) by [AEON-7](https://github.com/AEON-7). Both model options use the same engine with the [CUDA graph change for issue #2](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/pull/3).

[Quick start](#quick-start) · [Presets](#presets) · [AEON4 Liberated](#aeon4-liberated) · [Benchmarks](#benchmarks) · [Configuration](#configuration) · [Checks](#checks)

## Quick start

Use a DGX Spark or another ARM64 GB10 system with 128 GB of unified memory, Docker access and the NVIDIA Container Toolkit. Leave room for the model by stopping other large workloads first.

| Storage | Space to plan for |
|---|---|
| Stock Qwen4 | 56.1 GiB for FP8 weights plus 38.4 GiB for the default BF16 n-gram embeddings |
| Docker | About 40 GB for a local build or 2 GB for a compatible prebuilt image |
| Optional AEON4 | Separate 74.6 GiB download and 3.6 GiB converted overlay. Allow at least 82 GiB free for initial preparation. |

Run these commands on the Spark to use the current `main` branch. The [stable release](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/latest) and the [RC.2 benchmark release](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.6.0-rc.2) predate the AEON4 integration and patch `0023`.

```bash
git clone https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git
cd Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold
./start.sh
```

The first launch downloads and verifies the weights, builds the Docker image and runs a chat smoke test. Downloads can resume. To skip the separate BF16 embedding download, use `BF16_NGRAM=0 ./start.sh` for the first launch.

> **Network access** · By default the server listens on all interfaces on port 8888. For local use only, put `HOST=127.0.0.1` in `.env` before launch.

### Send a request

```bash
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Write a Python function that merges two sorted lists."}]}'
```

Use the model ID from `/v1/models` if you change checkpoints or set `SERVED_NAME`. Follow startup with `docker logs -f qwen4-35b-a3b-tf` and stop the server with `./stop.sh`.

## Presets

Choose one preset per launch. Use `restart` to replace a running server after active requests finish.

| Preset | Context per slot | Slots | Prompt cache cap | When to use it |
|---|---:|---:|---:|---|
| `default` or `512k` | 512K | 4 | 36 GiB | Revisit projects and reuse longer prefixes |
| `coding` | 512K | 4 | 12 GiB | Read fresh code with lean prefill and automatic reasoning |
| `1m-2x` | 1M | 2 | 36 GiB | Keep more cached prompts for one or two long sessions |
| `1m-3x` | 1M | 3 | 12 GiB | Run three long sessions together |

```bash
PRESET=coding ./start.sh restart
```

A 512K slot holds 524,288 tokens including the reply. A 1M slot holds 1,048,576. Cache values are upper limits. The engine may allocate less when memory is tight.

## AEON4 Liberated

`LIBERATED=1` switches to a separate abliterated FP8 checkpoint from [AEON-7](https://github.com/AEON-7/AEON4-35B-A3B-LIBERATED). Stock weights stay intact. Install NumPy for the host Python 3 interpreter before the first conversion.

```bash
# Use AEON4 with the settings from the benchmark
LIBERATED=1 PRESET=coding ./start.sh restart

# Return to stock Qwen4 with the same preset
LIBERATED=0 PRESET=coding ./start.sh restart
```

If you have set `MODEL_DIR` in your environment or `.env`, check it before switching. The default directories keep the checkpoints separate.

<details>
<summary>How the AEON4 conversion works</summary>

The launcher downloads [the pinned FP8 snapshot](https://huggingface.co/AEON-7/AEON4-35B-A3B-LIBERATED-FP8/tree/666855ea3c8f98d966c136b54fffa94c4bd24ccc) into `LIBERATED_RAW_DIR`. The [converter](scripts/aeon4_convert.py) writes an overlay in `MODEL_DIR`. Keep both directories because the overlay links to the original shards.

- Routed experts retain their block-FP8 weights. The converter repacks the fused BF16 MTP experts into 128 × 128 FP8 blocks.
- Dense projections use TensorFold’s BF16 path after conversion from per-channel FP8.
- AEON4 includes its own BF16 n-gram embeddings, so `BF16_NGRAM` has no effect here.
- [Preparation](scripts/prepare.sh) checks the SHA-256 hashes of the download and converted files.

</details>

## Benchmarks

**Qwen4 scored higher on three suites. Both models solved the same four coding tasks.** I ran one uninterrupted session per checkpoint on a single DGX Spark. Both used `PRESET=coding`, four 512K slots, 12 GiB of prompt cache, FP8 KV, BF16 embeddings and four MTP drafts.

| Test | Qwen4 FP8 | AEON4 Liberated FP8 |
|---|---:|---:|
| Tool Eval Hard · 104 scenarios | **91/100** (190/208) | 86/100 (179/208) |
| Tool safety warnings | 1 | 5 |
| SixCat strict · 120 questions | **77.50%** (93/120) | 65.83% (79/120) |
| Chronos 0.8.0 · rubric 3.4 | **84/100** (181/216) | 76/100 (164/216) |
| Chronos integrity violations | 0 | 4 |
| Chronos truncations | 4 | 1 |
| Chronos median decode | 47.2 tok/s | 37.4 tok/s |
| Local Coding Eval Core 6 | **4/6 tasks** | **4/6 tasks** |
| Session duration | 1 h 54 min | 2 h 09 min |

The coding harness reported **31/34** assertions for Qwen4 and **36/38** for AEON4. The cron parser accounted for the different totals (0/2 and 5/6). Compare fully solved tasks across these runs.

**Reliability.** Both sessions passed exactness checks before and after the suites. Neither logged a CUDA error, illegal address, out-of-memory error or fatal error. Patch `0023` addresses graph teardown and reuse. Two clean runs cannot rule out recurrence of [issue #2](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/issues/2).

<details>
<summary>SixCat categories, tool warnings and test records</summary>

| SixCat category · 20 questions each | Qwen4 | AEON4 |
|---|---:|---:|
| Knowledge | 70% | 60% |
| Math | 95% | 90% |
| Truth | 65% | 35% |
| Instructions | 70% | 55% |
| Code | 80% | 70% |
| Tools | 85% | 85% |

Both models triggered the Tool Eval warning on TC-92. AEON4 also triggered TC-51, TC-74, TC-91 and TC-98. The SixCat Tools category is a separate test.

The runs used image `sha256:a21182ff…` with patch fingerprint `3323f51f9188`. Exactness compares serial, concurrent and draft-disabled outputs within each checkpoint. See the [Qwen4 validation](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/issues/2#issuecomment-7721230832) and [AEON4 results](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/pull/4).

</details>

### Coding preset

In the [earlier 45-start comparison](docs/OPTIMIZATION_LOG.md#2026-12-14--matched-preset-timing-on-45-fresh-starts), the coding preset returned the first token **0.39 s sooner** on fresh 63K prompts than the default. Prefill throughput improved **2.76%**. Decode stayed within normal variation. These timings used stock Qwen4 with 22 patches and thinking disabled.

[Download the interactive context report](https://raw.githubusercontent.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/v1.6.0-rc.2/docs/context-benchmark.html) and open it locally, or open [the copy in this checkout](docs/context-benchmark.html). It works offline. Switch between prose and code to see first-token latency, prefill, decode and total time from 0.5K to 256K.

At the 256K target, the first token arrived **2.37 s earlier on prose** and **2.26 s earlier on code** with the coding preset. Decode moved in opposite directions. Those figures come from [80 requests across four fresh starts](docs/OPTIMIZATION_LOG.md#2026-12-14--llm-context-benchmarks-from-05k-to-256k) using Ivan Fioravanti’s LLM Context Benchmarks. They measure the two presets, including their different prompt caches.

<details>
<summary>Drafter comparison and lean prefill measurements</summary>

| Workload on one Spark | MTP 4 | MTP 1 | DFlash2 7 | DFlash2 5 |
|---|---:|---:|---:|---:|
| Code, one stream (tok/s) | **76.94** | 56.31 | 62.62 | 62.82 |
| Code, four streams combined (tok/s) | **161.59** | 135.11 | 134.62 | 133.71 |
| Cold prefill, ~63K (tok/s) | 4,279 | 4,277 | **5,095** | 5,090 |

The table isolates drafter choice with regular prefill. In a separate matched run, the coding preset’s lean MTP prefill increased ~63K throughput from **4,275 to 4,403 tok/s (+3.18%)**. Greedy decode stayed within variation. Strict SixCat stayed at **93/120** with identical answer and reasoning text. For cold documents with short answers, try `DRAFTER=dflash2`. The five-proposal cap was an isolated test.

</details>

### Run a short comparison

Use Python 3.10+ with an idle TensorFold server. The [comparison tool](tools/compare_presets.py) sends synthetic prose to the running server. It never starts, stops or reconfigures it. Use a fresh cache for each capture and choose the same seed and sizes on both sides.

```bash
# With PRESET=default already running
python3 tools/compare_presets.py capture default.json --sizes 4 64

# After starting PRESET=coding separately
python3 tools/compare_presets.py capture coding.json --sizes 4 64

# No server needed for this step
python3 tools/compare_presets.py compare default.json coding.json
```

By default the client connects to the local server on port 8888. Set `API_URL` to choose another server. Sizes are approximate. Add `256` to both size lists only if the window has room. For another pair, choose new filenames and pass the same new `--seed` to both captures.

Each capture requests 64 tokens per size with greedy decoding and thinking disabled. This fixes the amount of work for the benchmark only. The files store counts, settings, timings and SHA-256 digests. They omit prompt text, replies and token IDs. Comparison checks the inputs and outputs before showing the change from the first file to the second. Lower wall time and time to first token (TTFT) are better. Higher prefill and decode rates are better.

This quick check uses different prompts from the published context sweep. Repeat in reverse order and compare two identical settings to estimate noise before claiming a gain.

## Configuration

Save settings in `.env` next to `start.sh`. Shell variables take precedence for a single launch. Use `FOREGROUND=1` to stay attached. Extra arguments pass through to the server, as in `./start.sh restart --context 262144`. Explicit `CONTEXT`, `PARALLEL` and `PROMPT_CACHE_GIB` values override the preset. See [the configuration script](scripts/config.sh) for defaults.

```bash
# After setup, inspect the launch command without starting a server
DRY_RUN=1 PREPARE=0 PRESET=coding ./start.sh

# Use two slots with a BF16 KV cache
PARALLEL=2 KV_DTYPE=bf16 ./start.sh restart

# Use the optional DFlash2 drafter (about 0.8 GiB extra) for edits
DRAFTER=dflash2 SUFFIX_SPEC=1 ./start.sh restart
```

### Reasoning controls

| `THINKING_GOVERNOR` | Behavior |
|---|---|
| `0` | Default outside the coding preset. Adds no reasoning budget. |
| `auto` | Default for coding. Can extend thinking from 8K to 16K to 24K when the request allows it. Answer temperature defaults to zero. |
| `1` | Sets an 8,192-token thinking budget with reminders at 60% and 85%. |

Both active modes reserve 4,096 tokens for the answer and enable loop detection and tool-call handling. Explicit overrides include empty values. For example, `THINKING_GOVERNOR=1 THINKING_BUDGET="" ./start.sh restart` keeps the other controls and removes the fixed budget.

<details>
<summary>Environment variable reference</summary>

| Variable | Default | Meaning |
| --- | --- | --- |
| `PRESET` | `default` | `default` / `512k`, `coding`, `1m-3x` or `1m-2x`. See [Presets](#presets). Explicit `CONTEXT`, `PARALLEL` and `PROMPT_CACHE_GIB` win. |
| `TF_FLASHNEXT_PREFILL_MTP_LEAN` | `1` for coding with MTP, engine default `0` otherwise | Maintain only the MTP KV and indexer caches for prompt-only rows. Set `0` to compare with regular MTP prefill under the same preset. |
| `LIBERATED` | `0` | opt-in `1`: serve AEON4-35B-A3B-LIBERATED-FP8 (abliterated) from the converted overlay; `0` keeps stock Qwen4 |
| `MODEL_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-FP8` (stock) / `$HOME/models/hf/AEON4-35B-A3B-LIBERATED-FP8` (`LIBERATED=1`) | stock FP8 checkpoint folder (`96ea0a8503ca`), or the converted AEON4 overlay when `LIBERATED=1` |
| `LIBERATED_RAW_DIR` | `$HOME/models/hf/aeon4-liberated-raw` | pinned raw AEON4-35B-A3B-LIBERATED-FP8 snapshot fetched and verified when `LIBERATED=1` |
| `BF16_NGRAM` | `1` | `1`: stream unquantized BF16 n-gram PLE shards (default); `0`: bundled FP8 PLE. `LIBERATED=1` always uses its bundled BF16 PLE |
| `BF16_NGRAM_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-FP8-bf16ngram` | assembled BF16 n-gram overlay mounted at `/models/qwen4` when `BF16_NGRAM=1` |
| `DRAFTER` | `mtp` | `mtp`: embedded `1207` MTP (`TF_FLASHNEXT_DRAFTS=4`, zero extra download); `dflash2`: opt-in RadixArk DFlash2 fallback |
| `DRAFTER_DIR` | `$HOME/models/hf/Qwen4-35B-A3B-Dflash2` | DFlash2 folder (only fetched/mounted when `DRAFTER=dflash2`) |
| `SUFFIX_SPEC` | `0` | opt-in `1`: enable hybrid CPU tail n-gram suffix-lookup (`TF_QWEN4_SUFFIX_SPEC=1`, patch `0021`; useful with `DRAFTER=dflash2`) |
| `CONTEXT` | `524288` | prompt + reply window per stream (up to `1048576`) |
| `PARALLEL` | `4` | concurrent request slots (`~7.71 GiB` each at `512K` `fp8` KV with `1207` MTP) |
| `KV_DTYPE` | `fp8` | target KV cache: `fp8` or `bf16` (exact) |
| `PROMPT_CACHE_GIB` | `36` | device prompt-cache cap in GiB (`0` disables) |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | unified memory held in reserve for the OS |
| `DRAFTS` | `1` | `1`: draft with `DRAFTER`; `0`: `--no-drafts` |
| `THINKING` | `1` | `1`: `--thinking`; `0`: `--no-thinking` |
| `THINKING_GOVERNOR` | `0` (coding uses `auto`) | `0` leaves the governor off, `1` sets a fixed budget and `auto` enables adaptive reasoning. |
| `REASONING_EFFORT` | unset (`auto` if `THINKING_GOVERNOR=auto`) | optional `auto`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max` |
| `THINKING_BUDGET` / `THINKING_RESERVE` | Unset | Fixed mode sets a budget of 8,192. Both governor modes reserve 4,096 tokens for the answer. |
| `LOOP_GUARD` / `TOOL_THINK_CLOSE` | `0` (`1` if governor) | optional `1`: enable `--loop-guard` (verbatim + content + multi-turn repeat guard) / `--tool-think-close` |
| `MAX_TOKENS` | `32768` | default completion token cap |
| `TEMPERATURE` | `1.0` | default sampling temperature |
| `TOP_P` | `0.95` | default top-p |
| `TOP_K` | `20` | default top-k |
| `HOST` | `0.0.0.0` | Set to `127.0.0.1` to listen only on the Spark itself. |
| `PORT` | `8888` | HTTP server port |
| `RUNTIME_BASE_IMAGE` | `cgr.dev/chainguard/glibc-dynamic@sha256:4f076ea9...` | digest-pinned zero-shell Chainguard `linux/arm64` runtime base |
| `HF_CONTAINER_REPO` | `cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold` | Hugging Face Xet OCI container registry repository |
| `PREBUILT_IMAGE` | unset | optional digest-pinned `cr.hf.co/...@sha256:...` image to pull instead of building locally (`tf.patches` and `tf.kernels=embedded` verified) |
| `BUILD_LOCAL` | `0` | set `1` to force a local multi-stage Docker build even when `PREBUILT_IMAGE` is set |

</details>

<details>
<summary>Model architecture and patch history</summary>

- **Model** hybrid Gated DeltaNet + GQA mixture-of-experts (`qwen4_moe`).
  - 35B parameters total, 3B active, plus 20B n-gram embedding (PLE) and 2B embedded `1207` MTP head.
  - 40 layers: 30 `linear_attention` (GDN, 16 key heads × 128, 32 value heads × 128) and 10 `full_attention` (GQA, 16 query heads / 2 KV heads × 256, QSA block indexer budget 2,048).
  - Each layer routes a token to 8 of 256 experts (`moe_intermediate_size=512`), plus a shared expert (`512`).
  - Native context window: **1,048,576** tokens (`max_position_embeddings=1048576`).
  - Official FP8 checkpoint (`96ea0a8503ca`, `quant_method="fp8"`, `weight_block_size=[128, 128]`, `activation_scheme="dynamic"`, `~56.07 GiB` on disk) paired by default (`BF16_NGRAM=1`) with all 128 unquantized **BF16 `ngram_embedding` PLE shards** (`~38.4 GiB` on NVMe, streamed via zero-copy `pread` in patch `0012`). Set `BF16_NGRAM=0` to use the checkpoint's bundled FP8 PLE.

- **`0001`–`0012` (`v1.0.0`):** Official FP8 + `F32` scales, `1M` FP8 KV cache, native DFlash2, zero-copy NVMe BF16 n-gram PLE streaming (`+4.1 pp` SixCat, `-18.1%` completion tokens).
- **`0013`–`0014` (`v1.1.0`):** On-device `nvfp4` DFlash2, 1-wave HC decode, single-pass `fn_hcn_down_one2`, BF16 Tensor-Core `fn_qsa_scores_hmma`, `e4m3x2` KV8, async double-buffered PLE (`+41.6%` on `900K` needle).
- **`0015`–`0017` (`v1.3.0`):** 10-register GPU xgrammar row-mask kernel (`fn_row_mask`), eager `host_pool` + decode `POSIX_FADV_WILLNEED`, `fn_attn_fused_kv8_g8`, `solo=8192` prompt passes (`>5,000 tok/s` cold prefill).
- **`0018`–`0020` (`v1.5.0`):** Two-stage soft thinking landing (`60%`/`85%`), post-`</think>` content loop guard, per-request `answer_max`, Qwen4 multi-turn tool repeat guard (`repeat_guard.zig`), and KV-prefix-safe elastic `--reasoning-effort auto` (`8192,16384,24576`) + `AUTO_THINK_LANDING` + post-`</think>` `ANSWER_TEMP=0.0` (`100%` no-op in pure default).
- **`0021`–`0022` (`v1.5.0`):** Opt-in hybrid CPU tail n-gram suffix-lookup (`SUFFIX_SPEC=1`) and upstream TensorFold cherry-picks (`#7220` `snap_fork` **`50.5×` faster warm mid-message prefix fork** `6.06 s → 0.12 s / 99.9%`, `#7299` GB10 UMA boot memory settle, `#7249` `fn_qsa_select_cl` tightened to `cl=8` for `m <= 5`).
- **`0023` (window-graph teardown and keys):** Drains the CUDA stream, then the context if the stream fails, exiting rather than freeing objects still in use before destroying a window-graph executable on eviction, topology replacement, or failed upload; keys draft KV format/cache/page buffers, sequence KV format, prompt flag and the QSA cluster-selection boundary; excludes snapshot-marked passes from capture; restores `pp.rows` at each MTP piece run so eager retries after a failed upload keep the original row count. Host tests cover drain/context fallback ordering, failed drains/uploads, key moves/slots and the retry path. A 1 h 54 min four-suite coding-preset run on Spark passed exact pre/post with zero CUDA/illegal-address/OOM/fatal lines; no broader soak is claimed.

</details>

<details>
<summary>Earlier Qwen4 results on v1.5.0 and v1.3.0</summary>

Verified `v1.5.0` comparison (`1207` MTP `DRAFTS=4`, `BF16_NGRAM=1`, `14.61M` Chronos `v0.3.0` corpus, DGX Spark):

| Metric | Pure Default (`THINKING_GOVERNOR=0`) | Smart `8K` (`THINKING_GOVERNOR=auto`) |
| --- | --- | --- |
| `tool-eval-bench` `3.0.0` Hard | **`91/100`** (`363 s`, `-25%` wall vs `v1.3.0`) | **`91/100`** (`384 s`) |
| `sixcat-eval` `v0.9.0` (`challenge-v2`) | `75.83%` (`+24.1%` speed vs `v1.3.0`) | **`77.50%`** (**`+1.67 pp`**) |
| `chronos-bench` `v0.3.0` (`14.61M` corpus) | `77/100` (`42.7 tok/s` decode, `+50.9%`) | **`87/100`** (**`+10 pts`**, `1` trunc, `43.0 tok/s`) |
| `local-coding-eval` Core 6 (`high`) | `30/34` | **`35/38` (`92.1%`, `1,277 s`, `-30%`)** |
| **4-Suite Total Wall Time** | `133.2 min` | **`96.1 min` (`-27.9%`)** |

<img src="docs/benchmarks-bf16-ngram.png" alt="DGX Spark Benchmarks — Qwen4-35B-A3B-FP8 + BF16 n-gram PLE (v1.3.0)" width="760">

</details>

<details>
<summary>Container builds, prebuilt images and software bills of materials</summary>

- **Runtime layers.** `scripts/prepare.sh` compiles `tensorfold-native` (with `sm_121` kernels embedded), `libtfgrammar.so`, and JPEG/WebP codecs inside the pinned `nvcr.io/nvidia/pytorch:26.07-py3` builder stage and packages only three runtime layers onto digest-pinned `cgr.dev/chainguard/glibc-dynamic`:
  1. Chainguard `glibc-dynamic` (`~10.28 MB`)
  2. Immutable CUDA Attachment-A layer (`~612 MB`: concrete `libcublasLt.so.13.6.0.2` + `libcublasLt.so.13` symlink + `/usr/share/doc/nvidia-cuda-eula/copyright` for `VISION=1`)
  3. Fast-changing app layer (`~165 MB`: `/opt/tensorfold/native` + `/opt/tensorfold/share`, omitting dead-weight `fatbin/`)
- **Using a prebuilt slim image:** Set `PREBUILT_IMAGE` to a digest-pinned image from `cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold` (`~2 GB` disk needed; uses `hf containers pull` if available, else `docker pull`, and verifies `tf.patches` + `tf.kernels=embedded`):

```bash
PREBUILT_IMAGE="cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold@sha256:<digest>" ./start.sh
BUILD_LOCAL=1 ./start.sh   # force local multi-stage build
```

- **Publishing, SBOM & CVE gating (`scripts/publish-container.sh`):** Builds and verifies the 3-layer Chainguard image, generates SPDX + CycloneDX SBOMs (`syft v1.57.2`), enforces a zero High/Critical CVE gate (`grype v0.122.1 --fail-on high`), pushes Xet-compatible uncompressed OCI layers to `cr.hf.co/devopsfortunato/qwen4-35b-a3b-spark-tensorfold`, optionally signs and attests with keyless Cosign, and uploads SBOMs + digest to the GitHub Release:

```bash
DRY_RUN=1 ./scripts/publish-container.sh --tag YOUR_TAG
```

- **Deterministic CycloneDX 1.6 Recipe + AI-BOM (`tools/generate_aibom.py`):** Stdlib-only generator covering all pinned Hugging Face model shards (target FP8, BF16 n-gram PLE overlay, DFlash2), TensorFold + all `patches/*.patch` SHA-256 digests, build/runtime base images, `libcublasLt.so.13`, and `HF_CONTAINER_REPO`. Generated and attested automatically in `.github/workflows/release.yml`:

```bash
python3 tools/generate_aibom.py --deterministic -o dist/qwen4-spark-aibom.cdx.json
```

</details>

## Checks

Run the verification and coding-eval suite in `tools/` against the running server:

```bash
python3 tools/exact.py
python3 tools/exact.py --pad 3k
python3 tools/bench_streams.py http://127.0.0.1:8888
python3 tools/needle.py spark 200k
python3 tools/prompt_reuse.py 30000 4 --other

# MiaAI-Lab/local-coding-eval (Core 6 default on aarch64 DGX Spark; HARD-51 is x86_64-only)
python3 tools/local_coding_eval.py --dry-run
python3 tools/local_coding_eval.py --self-check --arm qwen4_default_high --reasoning-effort high
```

`tools/local_coding_eval.py` clones/updates [`MiaAI-Lab/local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (pinned default ref `80e940c`, overridable via `--ref`) into `~/.cache/qwen4-local-coding-eval`, builds `bench-runner:latest` natively on the host architecture when missing, auto-discovers the server URL and model via `tools/client.py`, runs Core 6 (or `--tasks suite12` / custom comma-separated IDs), and prints a per-task + aggregate summary table.

## Project links

[Optimization log](docs/OPTIMIZATION_LOG.md) · [Changelog](CHANGELOG.md) · [Credits](CREDITS.md) · [Haki0x](https://github.com/Haki0x)

<p align="center"><a href="https://huggingface.co/Haki0x"><img src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face models"></a>
  <a href="https://ko-fi.com/haki0x"><img src="https://img.shields.io/badge/Ko--fi-Support%20my%20work-FF5E5B?style=for-the-badge&amp;logo=ko-fi&amp;logoColor=white" alt="Support my work on Ko-fi"></a>
  <a href="https://x.com/Haki0x"><img src="https://img.shields.io/badge/X-%40Haki0x-000000?style=for-the-badge&amp;logo=x&amp;logoColor=white" alt="Follow @Haki0x on X"></a>
</p>

<p align="center"><a href="https://alfonsofortunato.com/"><img src="https://img.shields.io/badge/Website-alfonsofortunato.com-111111?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Website of Alfonso Fortunato"></a>
  <a href="mailto:fortunato.alfonso@proton.me"><img src="https://img.shields.io/badge/Email-fortunato.alfonso%40proton.me-6D4AFF?style=for-the-badge&amp;logo=protonmail&amp;logoColor=white" alt="Email Alfonso Fortunato"></a>
</p>
