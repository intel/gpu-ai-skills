# Troubleshooting SGLang Diffusion on Intel XPU

Read the log of a container that failed before removing it:
`docker logs sglang-diffusion-xpu 2>&1 | less`. The first error is the one to
fix; later ones are usually fallout.

## Errors, with evidence

| Symptom | Cause | Fix |
|---|---|---|
| `sglang serve: error: unrecognized arguments: --num-gpus 1`, container exits in seconds | `sglang serve` found no `model_index.json` and fell through to the LLM argument parser | Check the path. In the HF cache, `refs/main` with no `snapshots/` directory means the model was never downloaded. With `HF_HUB_OFFLINE=1` an uncached model fails exactly this way |
| `GatedRepoError: 401 Client Error ... model_index.json` | gated repo (FLUX.1-dev, FLUX.1-schnell), no token | `export HF_TOKEN=...` on the host before `docker run`; the launcher passes it through. Or serve a local copy with `--model-dir` |
| `UR_RESULT_ERROR_OUT_OF_RESOURCES` within seconds of the first request | the layout does not fit device memory | Wan2.2-A14B on 1 card always fails this way on 32 GB. Add cards with `--tp-size` |
| `UR_RESULT_ERROR_DEVICE_LOST`, or a request that never returns with the cards at 31.9 GB | a run at the memory limit; on B70 this is also when the xe driver logged engine resets | Use a layout with headroom. Check `dmesg` for `xe` resets before reusing the cards |
| image decodes, every pixel 0 | broken arithmetic in a precision path | not a client issue. Report the checkpoint and precision. Seen on B70 with MXFP8 Z-Image-Turbo under vLLM-Omni |
| `b64_json: null` and a relative `url` | `response_format` defaults to `url` | send `"response_format":"b64_json"` |
| b64 payload starts `\xff\xd8\xff` | default output is JPEG | send `"output_format":"png"` |
| `torch.xpu.device_count() == 0` | `--device /dev/dri` or the render group missing, or a UMD and kernel mismatch | see **sglang-xpu-run**, Common errors, `xpu count: 0` |
| `Conflict. The container name ... is already in use` | a container with that name exists | inspect it; reuse it, stop it if it is yours, or pick another `--name`. Never force-remove |

## Startup lines that look like failures but are not

- `UserWarning: Only CUDA, MUSA and NPU support GGUF quantization currently.`
- `Environment variable SGL_JIT_TORCH_INCLUDE is deprecated`
- `Numerics policy: cudnn TF32 and bf16 reduced-precision reduction enabled`

So never grep the log for readiness; poll `/health`.

## Lines worth reading

| Log line | Tells you |
|---|---|
| `server_args: {...}` | the resolved configuration: `num_gpus`, `tp_size`, `sp_degree`, `ulysses_degree`, offload flags, `trust_remote_code` |
| `Disabling component offload for <Pipeline> because minimum available memory ...` | the tuner kept the model resident |
| `Loaded transformer: ... model size: X GB, host mmap: ...` | an offloaded DiT; `vram:` instead means resident |
| `Initializing distributed environment with world_size=N, device=xpu:0` | the XPU device was found |
| `Using XPU attention backend on Intel XPU.` | attention runs on the XPU path |
| `cache-dit enabled in distributed environment` | `SGLANG_CACHE_DIT_ENABLED=true` took effect |
| `Pixel data generated successfully in X seconds` | one request's generation time |

## Privileges

`--privileged` was not needed for any run in this skill: 1 and 2 cards,
images and video, Arc Pro B70. Benchmark harnesses sometimes add it, together
with `CCL_*` tuning variables, as defaults shared with other engines; none of
them was required here. Add `--privileged` (`emit_launch.sh --privileged`)
only if a launch fails on device access with the minimal flags, and say so to
the user.

## Environment variables

| Variable | Purpose |
|---|---|
| `ZE_AFFINITY_MASK` | which physical cards the server sees; `--num-gpus` must equal the count |
| `FI_TCP_IFACE=lo` | pins oneCCL to loopback for multi-card runs on one host |
| `SGLANG_CACHE_DIT_ENABLED=true` | step caching (cache-dit) |
| `HF_TOKEN` | gated model downloads, and the startup `model_index.json` fetch |
| `HF_HUB_OFFLINE=1` | serve only from the cache; needs a complete snapshot |
