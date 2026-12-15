# Qwen4 settings

[Quick start](../README.md#quick-start) · [Presets](../README.md#presets) · [Model files](#model-files) · [Benchmarks](BENCHMARKS.md)

Use [`.env.example`](../.env.example) as a starting point. Put one `KEY=value` per line in `.env` beside `start.sh`. Use absolute paths because the file does not expand `~`, `$HOME` or commands. Shell values override the file. Explicit values override [preset defaults](../README.md#presets). Extra server arguments come last.

```bash
DRY_RUN=1 PRESET=coding ./start.sh              # Preview the Docker command
PRESET=coding PARALLEL=2 ./start.sh restart     # Apply for this run
./start.sh restart                              # Return to .env
```

A plain `./start.sh` leaves an existing server alone. Restarting or stopping cuts off active requests. To follow startup, use `docker logs -f qwen4-35b-a3b-tf`.

## Connect from another machine

Keep the example's loopback binding. From your computer, replace `user@spark` with your SSH destination and leave the tunnel open.

```bash
ssh -N -L 8888:127.0.0.1:8888 user@spark
```

Point your client at `http://127.0.0.1:8888/v1`. Check `curl -fsS http://127.0.0.1:8888/v1/models` for the model ID. For a quick chat from the checkout, run `python3 tools/client.py --stream "Write a Python binary search."`.

| Variable | Default | What it controls |
|---|---|---|
| `HOST` | `0.0.0.0` | All interfaces. The example file limits access to `127.0.0.1`. |
| `PORT` | `8888` | HTTP port on the host. |
| `SERVED_NAME` | Checkpoint name | Model ID returned by `/v1/models`. |
| `TENSORFOLD_API_KEY` | Unset | Require a bearer token. Pass the key through the environment. |
| `CONTAINER_NAME` | `qwen4-35b-a3b-tf` | Name used by both launcher scripts. |
| `FOREGROUND` | `0` | Use `1` to follow logs in the terminal. Ctrl+C stops the server. |
| `WAIT_TIMEOUT` | `1800` | Seconds to wait for a healthy server after launch. |

The Python tools read exported `API_URL`, `API_KEY` and `MODEL`. They do not source the launcher's `.env`.

## Memory and context

| Variable | Default preset | What it controls |
|---|---|---|
| `PRESET` | `default` | Also accepts `512k`, `coding`, `1m-2x` and `1m-3x`. |
| `CONTEXT` | `524288` | Prompt plus reply tokens per slot, up to 1,048,576. |
| `PARALLEL` | `4` | Concurrent requests. Each default slot uses about 7.71 GiB. |
| `MAX_TOKENS` | `32768` | Default output token limit per request. |
| `PROMPT_CACHE_GIB` | `36` | Cap for reused prefixes. Actual capacity depends on free memory. `0` disables it. |
| `KV_DTYPE` | `fp8` | `bf16` uses more memory. Try `PARALLEL=2` with it. |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Memory reserved for the operating system. |

## Reasoning and sampling

| Variable | Default | What it controls |
|---|---|---|
| `THINKING` | `1` | Set `0` for direct answers. |
| `THINKING_GOVERNOR` | `0`, or `auto` for coding | `0` adds no budget. `1` sets 8,192 tokens. `auto` can extend thinking from 8K to 16K to 24K when the request allows it. |
| `REASONING_EFFORT` | Unset, or `auto` with automatic budgeting | `auto`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. |
| `THINKING_BUDGET` | Unset, or `8192` in fixed mode | Override the thinking budget. An empty value removes the fixed cap. |
| `THINKING_RESERVE` | Unset, or `4096` with either governor | Tokens reserved for the answer. |
| `LOOP_GUARD`, `TOOL_THINK_CLOSE` | `0`, or `1` with either governor | Detect repeats and close thinking for tool calls. |
| `TEMPERATURE`, `TOP_P`, `TOP_K` | `1.0`, `0.95`, `20` | Sampling defaults. The automatic governor sets answer temperature to zero. |

## Speculative decoding

The embedded multi-token prediction head (MTP) proposes four tokens at a time. It ships with the model.

| Variable | Default | What it controls |
|---|---|---|
| `DRAFTS` | `1` | Switch drafting on or off. The draft length is a separate setting. |
| `DRAFTER` | `mtp` | Set `dflash2` to download and mount the [RadixArk drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). |
| `QWEN4_PREFILL_MTP_LEAN` | `1` with coding and MTP, otherwise `0` | Keep only MTP KV and indexer caches for prompt rows. Set `0` for regular prefill. |
| `SUFFIX_SPEC` | `0` | Set `1` to try suffix lookup with DFlash2 for edits. |

The launcher translates `QWEN4_PREFILL_MTP_LEAN` to TensorFold's `TF_FLASHNEXT_PREFILL_MTP_LEAN`. Both names work. A shell setting beats either spelling in `.env`. Within the same source, the Qwen4 spelling wins.

```bash
PRESET=coding QWEN4_PREFILL_MTP_LEAN=0 ./start.sh restart
DRAFTER=dflash2 SUFFIX_SPEC=1 ./start.sh restart
DRAFTS=0 ./start.sh restart
```

Use `DRAFTER=dflash2` for a host checkpoint. A raw `--drafter` requires a path already visible in the container. The launcher uses the DFlash2 memory estimate for that path. Both `--drafter` and `--no-drafts` remove the embedded MTP defaults.

## Model files

The default download uses about 56.1 GiB for Qwen4 FP8 and 38.4 GiB for BF16 n-gram embeddings. Set `BF16_NGRAM=0` before first launch to use the bundled FP8 embeddings. Keep that setting in `.env` to skip the separate download on future starts.

| Variable | Default under `$HOME/models/hf/` | Purpose |
|---|---|---|
| `MODEL_DIR` | `Qwen4-35B-A3B-FP8` | Stock weights. Switches to `AEON4-35B-A3B-LIBERATED-FP8` with `LIBERATED=1`. |
| `BF16_NGRAM_RAW_DIR` | `qwen4-bf16-ngram-raw` | Original BF16 shards. |
| `BF16_NGRAM_DIR` | `Qwen4-35B-A3B-FP8-bf16ngram` | Assembled stock overlay. |
| `DRAFTER_DIR` | `Qwen4-35B-A3B-Dflash2` | Optional DFlash2 weights, about 0.8 GiB. |
| `LIBERATED_RAW_DIR` | `aeon4-liberated-raw` | Original AEON4 shards. |

### AEON4 Liberated

`LIBERATED=0` serves stock Qwen4. Set `1` for the [abliterated FP8 checkpoint](https://huggingface.co/AEON-7/AEON4-35B-A3B-LIBERATED-FP8/tree/666855ea3c8f98d966c136b54fffa94c4bd24ccc) authored by [AEON-7](https://github.com/AEON-7/AEON4-35B-A3B-LIBERATED). Install NumPy for the host Python 3 interpreter. Allow at least 82 GiB for preparation and check that 8 GiB remain free on the overlay filesystem after download. Leave `MODEL_DIR` unset when switching to keep the default directories separate.

```bash
LIBERATED=1 PRESET=coding ./start.sh restart   # AEON4
LIBERATED=0 PRESET=coding ./start.sh restart   # Stock Qwen4
```

Keep the raw files and converted overlay together. The [converter](../scripts/aeon4_convert.py) links the routed experts and BF16 embeddings, converts dense weights to BF16 and repacks the MTP experts to block FP8. AEON4 already includes BF16 embeddings, so `BF16_NGRAM` has no effect.

## Build and runtime

| Variable | Default | What it controls |
|---|---|---|
| `PREPARE` | `auto` | `1` runs preparation again. `0` skips it and requires ready files. |
| `MODEL_FETCH`, `BF16_NGRAM_FETCH`, `DRAFTER_FETCH` | `1` | Fetch missing files for the selected setup. |
| `HF_TOKEN` | Unset | Optional Hugging Face download token. |
| `PREBUILT_IMAGE` | Unset | An optional image pinned by digest. Plan for 2 GB under Docker instead of 40 GB for a local build. |
| `BUILD_LOCAL` | `0` | `1` selects the local build when an image needs preparing. |
| `VISION`, `VISION_URLS` | `0`, `0` | Enable image inputs and optional URL fetching. `VISION_MAX_IMAGES` and `VISION_IMAGE_TOKENS` limit them. |

[Preparation](../scripts/prepare.sh) builds TensorFold with embedded GB10 kernels in the NVIDIA PyTorch builder. The runtime uses a pinned Chainguard glibc image. Prebuilt images must match the recipe's patch fingerprint and include embedded kernels. Release archives contain the recipe. Weights and container images are separate.

[All build pins and paths](../scripts/config.sh) · [Container publishing](../scripts/publish-container.sh) · [Generate the AI bill of materials](../tools/generate_aibom.py) · [Licenses](../NOTICE)
