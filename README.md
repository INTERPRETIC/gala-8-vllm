# gala-8-vllm

Serve [GALA-8-NVFP4](https://huggingface.co/InterpreticAI/GALA-8-NVFP4) on one NVIDIA RTX 5090 through vLLM's OpenAI-compatible API. GALA-8 is INTERPRETIC AI's long-context edition of Inkling 2 Mini. It uses **compressed latent KV** at **2,304 bytes (2.25 KiB) per token** for the full-attention layers. The 1M context limit is 1,048,576 tokens including the response.

## Requirements

| GPU | vLLM image | Weights | Patch set |
|---|---|---|---|
| RTX 5090 (32 GB, SM120) | `vllm/vllm-openai:v0.35.0` | [InterpreticAI/GALA-8-NVFP4](https://huggingface.co/InterpreticAI/GALA-8-NVFP4) | `patches/rtx5090/` |

The Docker launcher requires Docker with NVIDIA GPU support. Use the Hugging Face CLI (`hf`) to download the full checkpoint, including the tokenizer, processor and `mtp.safetensors`.

## Quick start

### Docker with read-only mounts

```bash
git clone https://github.com/INTERPRETIC/gala-8-vllm
cd gala-8-vllm
hf download InterpreticAI/GALA-8-NVFP4 --local-dir "$HOME/models/GALA-8-NVFP4"
MODEL_DIR="$HOME/models/GALA-8-NVFP4" bash demo_serve.sh --docker
```

The launcher mounts the model directory and eight Python files read-only. Docker publishes port 8000 on the host by default. Keep the API on a trusted network.

### Inside the vLLM container

From the cloned repository, set the path to the model as seen inside the container.

```bash
export MODEL_DIR=/path/to/GALA-8-NVFP4
bash demo_serve.sh
```

Direct mode runs the installer before starting vLLM. To install separately, run the kernel checks or restore the original sources after stopping the server, use the following commands in the container.

```bash
bash apply_patches.sh rtx5090
python3 tests/test_mla_int4_sm120.py
bash apply_patches.sh rtx5090 --restore
```

The installer backs up the original files under `.backup_gala8_rtx5090` in the vLLM package and byte-compiles the patched files. Use a clean v0.35.0 environment with write access to the package.

## Query the server

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gala-8",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "reasoning_effort": "none",
    "temperature": 0,
    "max_tokens": 1024
  }'
```

If a response reaches `finish_reason=length` before returning visible text, increase `max_tokens` within the remaining context budget.

## Launcher options

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | required | Local checkpoint directory |
| `SERVED_NAME` | `gala-8` | Model ID in API requests |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `MAX_MODEL_LEN` | `1048576` | Maximum tokens per sequence |
| `MAX_NUM_BATCHED_TOKENS` | `2048` | Tokens scheduled per step |
| `MAX_NUM_SEQS` | `32` | Maximum concurrent sequences |
| `ENABLE_SPEC` | `1` | DSpark with seven draft tokens per step. Set to `0` to disable. |
| `VLLM_SITE` | `/usr/local/lib/python3.14/dist-packages/vllm` | Package path for Docker mounts |

The launcher enables FP8 KV for window layers and prefix caching. Append additional `vllm serve` flags to either launch command. If the startup log reports insufficient KV capacity, reduce `MAX_MODEL_LEN`.

## Verification

Run the API probes from an environment with Python, Requests and Pillow while the server is idle. The short checks cover arithmetic, Chinese, Python, a two-color image and single-request decoding. Inspect the generated Python before running it. Each long check inserts a random number halfway through a prompt and verifies the reply. The largest prompt reserves 512 tokens for generation.

```bash
python3 tests/probe_server.py short
python3 tests/probe_server.py 32768 131072 524288 1048064
```

The script reads vLLM's local `/metrics` endpoint before and after each request. Prefill throughput uses uncached input tokens divided by prefill time. Decode throughput uses generated tokens after the first divided by decode time. Both timings exclude HTTP overhead. The output also reports the API finish reason and checks the last 200 generated tokens, or the whole response if shorter, for repeated sequences.

## Files changed

All patched modules live in `patches/rtx5090/`. The paths below are relative to the installed `vllm` package.

| Destination | Purpose |
|---|---|
| `models/inkling2/configs.py` | Read and validate `kv_compression` |
| `models/inkling2/nvidia/model.py` | Load the checkpoint weights |
| `models/inkling2/nvidia/attention.py` | Connect the model to the compressed latent KV cache |
| `models/inkling2/nvidia/ops/mla_int4_sm120.py` | Add SM120 cache and attention kernels |
| `models/inkling2/nvidia/ops/attention_sm90.py` | Apply the window mask to paged reads |
| `models/inkling2/speculator_config.py` and `models/inkling2/nvidia/dspark.py` | Configure DSpark and its draft cache |
| `models/inkling/nvidia/sconv_swa_attn.py` | Manage convolution state alongside the KV cache |

## License

Apache-2.0. The patches include modified vLLM sources with their original SPDX headers. See the [Inkling 2 acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy/).
