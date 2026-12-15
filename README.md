<h1 align="center">Qwen4-35B-A3B-FP8 on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://github.com/Haki0x">Haki0x</a>
  <br>
  <sub><b>Qwen4-35B-A3B-FP8 (`1207` MTP) + BF16 n-gram PLE</b> · 512K×4 / 1M×3 · patches <code>0001</code>–<code>0023</code> · 0-CVE Chainguard</sub>
</p>

<p align="center">
  <a href="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml"><img src="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/latest"><img src="https://img.shields.io/github/v/release/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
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

Run [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on **one NVIDIA DGX Spark**. The OpenAI-compatible API serves four 512K sessions by default, with tool calls, structured output and an optional 1M context.

The Qwen team authored the model. [Ash Hart](https://github.com/ashhart) and contributors built [TensorFold](https://github.com/ashhart/TensorFold) ([pinned commit](https://github.com/ashhart/TensorFold/commit/3d0b1b5043a04b595c9ec5241af0f731054613df)). [MiaAI-Lab](https://github.com/MiaAI-Lab) authored the [Spark recipes](CREDITS.md#recipe) adapted here. NVIDIA supplies the [build image](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch). [AEON-7](https://github.com/AEON-7) authored the optional [AEON4 checkpoint](https://huggingface.co/AEON-7/AEON4-35B-A3B-LIBERATED-FP8).

**Default image** · `tensorfold-qwen4:main-3d0b1b5` builds locally on first launch.

**Results** · [Benchmarks and method](docs/BENCHMARKS.md) · [Context report](docs/context-benchmark.html) · [Release notes](CHANGELOG.md)

---

## Quick start

Run these commands on the Spark. You need 128 GB of unified memory, Docker with GPU access, NVIDIA Container Toolkit, Git, curl and Python 3.10+. Allow **100 GiB for weights** and **40 GB for the Docker build**.

1. **Get the recipe**

   ```bash
   git clone --depth 1 --branch v1.6.0 https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git qwen4
   cd qwen4
   ```

2. **Set up the environment**

   ```bash
   cp -n .env.example .env
   ```

   The example keeps the API on `127.0.0.1`. To use it from your laptop, [open an SSH tunnel](docs/CONFIGURATION.md#connect-from-another-machine).

3. **Start**

   ```bash
   ./start.sh
   ```

   The launcher builds the image, downloads and verifies the weights, then sends a test request. Wait for **LIVE**. Rerun the command to resume an interrupted download.

4. **Check the model and send a request**

   ```bash
   curl -fsS http://127.0.0.1:8888/v1/models
   curl -fsS http://127.0.0.1:8888/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Write a Python binary search."}],"chat_template_kwargs":{"enable_thinking":false}}'
   ```

---

## Default profile

| Setting | Default |
| --- | --- |
| API | `http://127.0.0.1:8888/v1` with the example file |
| Model ID | `Qwen4-35B-A3B-FP8` |
| Context | 524,288 tokens per slot, including the reply |
| Concurrency | 4 requests at once |
| Memory | FP8 KV, up to 36 GiB of prompt cache, 8 GiB reserved for the OS |
| Speculative decoding | Built-in MTP proposes 4 tokens per step |
| Output | Thinking on, up to 32,768 tokens per reply by default |

### Presets

| `PRESET` | Context × slots | Cache cap | Best for |
| --- | --- | --- | --- |
| **`default`** or `512k` | 512K × 4 | 36 GiB | Returning to long conversations |
| **`coding`** | 512K × 4 | 12 GiB | Fresh code prompts with lean prefill and adaptive thinking |
| `1m-2x` | 1M × 2 | 36 GiB | Two long sessions with more prefix reuse |
| `1m-3x` | 1M × 3 | 12 GiB | Three long sessions at once |

---

## .env switches

Edit [`.env`](.env.example) for persistent settings. Shell values override the file for one launch. Wait for active requests to finish before restarting or stopping.

```bash
PRESET=coding ./start.sh restart   # Try the coding preset
./start.sh restart                 # Apply .env
./stop.sh                          # Stop and keep the weights
```

### Weights and drafting

| Variable | Default | What it does |
| --- | --- | --- |
| **`LIBERATED`** | `0` | `1` selects [AEON4 Liberated](docs/CONFIGURATION.md#aeon4-liberated). Install NumPy, allow 82 GiB and leave `MODEL_DIR` unset when switching. |
| `BF16_NGRAM` | `1` | Set `0` before the first stock download to save 38.4 GiB with FP8 embeddings. |
| `DRAFTS` | `1` | Set `0` to disable speculative decoding. |
| `DRAFTER` | `mtp` | `dflash2` downloads a separate drafter. |
| `QWEN4_PREFILL_MTP_LEAN` | `1` for coding with MTP, otherwise `0` | Use `0` for regular prompt processing. |

### Thinking and API

| Variable | Default | What it does |
| --- | --- | --- |
| `THINKING` | `1` | Set `0` for direct answers. |
| `THINKING_GOVERNOR` | `0`, or `auto` for coding | `1` sets an 8K thinking budget. `auto` can extend it to 16K or 24K. |
| `HOST` | `0.0.0.0` if unset | The example sets `127.0.0.1` for local access. |
| `PORT` | `8888` | Change the HTTP port. |

### Context and memory

| Variable | Default | What it does |
| --- | --- | --- |
| `CONTEXT` | `524288` | Set the window per slot, up to `1048576`. |
| `PARALLEL` | `4` | Reduce the number of slots to free memory. |
| `PROMPT_CACHE_GIB` | `36` | Cap the space for reusable prefixes. `0` disables reuse. |

These values follow the [preset](#presets) unless you override them. [Full settings and examples](docs/CONFIGURATION.md).

---

## What speed to expect

| Workload | Measured on one Spark |
| --- | --- |
| Stock Qwen4, coding preset | 47.2 tokens/s median decode on Chronos 0.8.0 |
| AEON4, same setup | 37.4 tokens/s median decode on Chronos 0.8.0 |
| Fresh 63K prompt, stock Qwen4 | 4,290 tokens/s prefill with default, 4,409 with coding |

The [checkpoint comparison](docs/BENCHMARKS.md#stock-qwen4-and-aeon4) used one session per model on the 23-patch image. The [earlier preset test](docs/BENCHMARKS.md#coding-preset) used 22 patches with thinking off. Coding returned the first token 0.39 seconds sooner at 63K. Decode speed stayed within normal variation.

---

## Thinking and `max_tokens`

Thinking and the visible answer share the output limit. If a short request ends with `finish_reason: "length"` before you see an answer, raise `max_tokens` or use `"chat_template_kwargs":{"enable_thinking":false}` as in the quick start.

## If startup fails

Check `docker logs --tail 80 qwen4-35b-a3b-tf`. If memory is tight, retry with `PARALLEL=2 ./start.sh`. If you switched models, use the ID from `/v1/models` in your client.

---

## Files

| Path | Purpose |
| --- | --- |
| [`.env.example`](.env.example) | Settings to copy and edit |
| [`start.sh`](start.sh) · [`stop.sh`](stop.sh) | Start, restart or stop the service |
| [`scripts/prepare.sh`](scripts/prepare.sh) | Verify weights and build the runtime |
| [`tools/`](tools/) | [Run speed, exactness and recall checks](docs/BENCHMARKS.md#checks) |
| [`patches/`](patches/) | TensorFold changes for this recipe |

## Credits

[Authors and upstream projects](CREDITS.md) · README layout adapted from [MiaAI-Lab’s DGX Spark guide](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark/blob/a8b4636710068fd30edb98e1365d567086cc208e/README.md).
