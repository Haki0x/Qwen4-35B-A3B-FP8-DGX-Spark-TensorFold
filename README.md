# Qwen4 on one DGX Spark

Run [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) with an OpenAI-compatible API, **four 512K context windows** and built-in speculative decoding.

The Qwen team authored the model. [Ash Hart](https://github.com/ashhart) and contributors built [TensorFold](https://github.com/ashhart/TensorFold) ([pinned commit](https://github.com/ashhart/TensorFold/commit/3d0b1b5043a04b595c9ec5241af0f731054613df)). [MiaAI-Lab](https://github.com/MiaAI-Lab) authored the [Spark recipes](CREDITS.md#recipe) adapted here. NVIDIA supplies the [build image](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch). [AEON-7](https://github.com/AEON-7) authored the optional [AEON4 checkpoint](https://huggingface.co/AEON-7/AEON4-35B-A3B-LIBERATED-FP8).

## Quick start

On the Spark, use an account with Docker GPU access. You need an ARM64 GB10 with 128 GB of unified memory, NVIDIA Container Toolkit, Git, curl and Python 3.10+. Allow **100 GiB for the model** and **40 GB for the Docker build**.

```bash
git clone --depth 1 --branch v1.6.0 https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git qwen4
cd qwen4
cp -n .env.example .env
./start.sh
```

The first start builds the image, downloads and verifies the weights, then sends a test request. Wait for **LIVE**. Downloads resume if you rerun `./start.sh`.

The example binds to `127.0.0.1` on the Spark. Without a `HOST` setting, the server listens on all interfaces. [Connect from another machine](docs/CONFIGURATION.md#connect-from-another-machine).

## Send a request

**Base URL** `http://127.0.0.1:8888/v1` · **Model** `Qwen4-35B-A3B-FP8`

```bash
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Write a Python binary search."}]}'
```

Use `GET /v1/models` to check the model ID. The server also supports tool calls, structured output and `/v1/messages`.

## Presets

| Set `PRESET` to | Context per slot | Slots | Cache cap | Use it for |
|---|---:|---:|---:|---|
| `default` or `512k` | 512K | 4 | 36 GiB | Revisiting long conversations |
| `coding` | 512K | 4 | 12 GiB | Fresh code, lean prompt processing and adaptive reasoning |
| `1m-2x` | 1M | 2 | 36 GiB | Two long sessions with more prompt reuse |
| `1m-3x` | 1M | 3 | 12 GiB | Three long sessions at once |

## Configuration

Edit [`.env`](.env.example) for persistent settings. Shell values override it for one launch. **Wait for requests to finish** before restarting or stopping.

```bash
PRESET=coding ./start.sh restart     # Switch to coding for this launch
./start.sh restart                   # Apply the settings in .env
./stop.sh                            # Stop the server and keep the weights
```

| Variable | Default | Change it to |
|---|---|---|
| `PORT` | `8888` | A free HTTP port |
| `PARALLEL` | `4` | Fewer slots to save memory |
| `CONTEXT` | `524288` | Tokens per slot, including the reply |
| `THINKING` | `1` | `0` for direct answers |
| `QWEN4_PREFILL_MTP_LEAN` | `1` for coding with MTP, otherwise `0` | `0` for regular prompt processing |
| `BF16_NGRAM` | `1` | `0` before first launch to save 38.4 GiB |
| `LIBERATED` | `0` | `1` for [AEON4 Liberated](docs/CONFIGURATION.md#aeon4-liberated), a separate download |

[All settings and examples](docs/CONFIGURATION.md) · [Benchmarks and checks](docs/BENCHMARKS.md) · [Release notes](CHANGELOG.md) · [Credits](CREDITS.md)

[Alfonso Fortunato](https://alfonsofortunato.com/) · [Haki0x](https://github.com/Haki0x) · [Hugging Face](https://huggingface.co/Haki0x) · [Ko-fi](https://ko-fi.com/haki0x) · [X](https://x.com/Haki0x) · [Email](mailto:fortunato.alfonso@proton.me)
