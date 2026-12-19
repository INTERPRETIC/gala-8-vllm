# gala-8-vllm

RTX 5090 patches for [GALA-8-NVFP4](https://huggingface.co/InterpreticAI/GALA-8-NVFP4) with `vllm/vllm-openai:v0.35.0`. Hardware validation is in progress.

```bash
MODEL_DIR=/path/to/GALA-8-NVFP4 bash demo_serve.sh --docker
```

Inside the container, use `bash apply_patches.sh rtx5090` to install, `python3 tests/test_mla_int4_sm120.py` to check the kernels and `bash apply_patches.sh rtx5090 --restore` to restore the original files.

## License

Apache-2.0. The patches include modified vLLM sources.
