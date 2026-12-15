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
