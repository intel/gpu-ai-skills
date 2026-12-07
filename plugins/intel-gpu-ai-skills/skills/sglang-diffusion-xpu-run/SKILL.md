---
name: sglang-diffusion-xpu-run
description: "Serve a text-to-image or text-to-video diffusion model (Z-Image, FLUX.1, SDXL, Wan2.2) with SGLang Diffusion (`sglang serve` on a diffusers checkpoint) on Intel Arc / Arc Pro B-series GPUs (XPU). Pins the validated `lmsysorg/sglang:vX.Y.Z-xpu` release image, then covers the container flag set for Intel DRM devices, single-card and multi-card layouts (`--num-gpus`, `--tp-size`), SGLang's automatic CPU offload on 32 GB cards, the OpenAI-style image and async video endpoints, and output-validated smoke tests that decode the PNG pixels and the MP4. Use for any SGLang diffusion, image generation or video generation request on Intel XPU. Not for text LLM serving with SGLang (use sglang-xpu-run) or for vLLM-Omni (use vllm-omni-xpu-run)."
---

# sglang-diffusion-xpu-run

SGLang ships a diffusion runtime (`sglang.multimodal_gen`) next to its LLM
server. `sglang serve --model-path <diffusers checkpoint>` detects the
checkpoint's `model_index.json` and starts the diffusion server instead of
the LLM one, with OpenAI-style `/v1/images/generations` and an asynchronous
`/v1/videos` job API. On Intel XPU it runs from the same per-release image as
**sglang-xpu-run**.

Facts to apply (re-verify live; release pins and model support move):

- **Image: `lmsysorg/sglang:v0.5.23-xpu`**, the tag this pack validated. No
  `latest-xpu` exists. It is built from upstream `docker/xpu.Dockerfile` at
  the release tag (torch 2.14.0+xpu, diffusers 0.38.0, cache-dit 1.3.0), and
  has no entrypoint: the command after the image is `sglang serve ...` in full.
- **Diffusion is chosen by the checkpoint, not by a flag.** If the server
  cannot read `model_index.json` it falls through to the LLM parser and exits
  with `unrecognized arguments: --num-gpus`. See Common errors.
- **Offload is SGLang's call.** On a 32 GB card it enables DiT and text
  encoder CPU offload by itself when the components do not fit, and disables
  it when they do. Leave it alone unless a run fails; confirm what it chose
  from the `server_args` log line (step 5).
- **`--num-gpus N` is the GPU budget; the split is separate.** With only
  `--num-gpus`, SGLang picks the parallelism itself. `--tp-size N` shards the
  DiT weights, which is what Wan2.2 video needs on 32 GB cards.

Upstream docs: <https://docs.sglang.io/docs/hardware-platforms/xpu> and the
diffusion README in the image, `sglang/multimodal_gen/README.md`.

## What was validated

Arc Pro B70 (32 GB per card), `lmsysorg/sglang:v0.5.23-xpu`, 2026-11-25,
minimal flags as emitted by `scripts/emit_launch.sh` (no `--privileged`,
remote code off); every result passed `scripts/smoke_test.py` (decoded PNG,
not flat):

| Model | Cards | Layout SGLang resolved | Result |
|---|---|---|---|
| `Tongyi-MAI/Z-Image-Turbo` | 1 | DiT resident, text encoder offloaded | 512x512, 8 steps: pass, peak 23.3 GB |
| `black-forest-labs/FLUX.1-schnell` | 1 | DiT and text encoders offloaded | 1024x1024, 4 steps: pass, peak 25.9 GB |
| `Tongyi-MAI/Z-Image-Turbo` | 2 | `--num-gpus 2` alone: Ulysses SP 2 | 512x512, 8 steps: pass, peak 23.9 GB per card |
| `Tongyi-MAI/Z-Image-Turbo` | 2 | `--tp-size 2`, nothing offloaded | 512x512, 8 steps: pass, peak 16.3 GB per card |
| `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | 2 | `--tp-size 2`, DiT and text encoder offloaded | 832x480, 17 frames, 4 steps: valid MP4 on `v0.5.22` (2026-11-04); not re-run on `v0.5.23` |

The `v0.5.22` measurements (SDXL, FLUX.1-dev, Wan2.2 at 81 frames on 2 and 4
cards) and the cells that fail are in `references/layouts-and-offload.md`.

## Workflow

### 1. Preflight (read-only)

```sh
xpu-smi discovery                                 # card count, model, VRAM
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' | grep -E 'lmsysorg/sglang.*xpu'
docker ps -a --filter "name=sglang-diffusion-xpu" --format '{{.Names}} {{.Status}}'
ss -ltn | grep -E ':30000\b' || echo "port 30000 free"
df -h /var/lib/docker                             # the image is ~37 GB
```

If `xpu-smi discovery` shows no device, stop and route to
**xpu-runtime-preflight** / **xpu-system-setup**. Never stop or remove
containers you did not start; pick another `--name` / `--port` instead.

### 2. Get the image

```sh
IMG=lmsysorg/sglang:v0.5.23-xpu
docker image inspect "$IMG" >/dev/null 2>&1 || docker pull "$IMG"   # ~37 GB
docker run --rm "$IMG" python3 -c \
    "import importlib.metadata as m; print('sglang', m.version('sglang'), 'diffusers', m.version('diffusers'))"
```

**Confirm with the user before pulling**: it needs about 37 GB free. A newer
`v<version>-xpu` tag is unvalidated here; check the UMD pairing first, as
**sglang-xpu-run** describes (`xpu count: 0` under its Common errors).

### 3. Plan the layout

Read the card count from step 1 and pick a row. 32 GB per card:

| Model | Cards | Flags |
|---|---|---|
| Z-Image-Turbo, FLUX.1-dev / schnell, SDXL | 1 | none; SGLang offloads FLUX.1 by itself |
| the same | 2 | `--num-gpus 2` alone, or `--tp 2` for weight sharding. A second card does not always help (below) |
| Wan2.2-T2V-A14B | 2 or 4 | `--tp 2` or `--tp 4`, `--vae-tiling`; SGLang offloads the DiT and text encoder |
| Wan2.2-T2V-A14B | 1 | **does not run**: every request fails with `UR_RESULT_ERROR_OUT_OF_RESOURCES` |

Measured on B70: SGLang gains at most 1.6x from a second card on images, and
is slower on 2 cards than on 1 for every SDXL cell, FLUX.1-schnell at 512 and
FLUX.1-dev at 512 with 20 steps. Prefer one card for images unless the user
asks for more. Details and the layouts that hung or
ran out of memory: `references/layouts-and-offload.md`.

### 4. Launch

Confirm the image, model, cards and port with the user before running
`docker run`: it binds host GPUs, and a first run downloads multi-GB weights.
Generate the command with `scripts/emit_launch.sh`:

```sh
bash scripts/emit_launch.sh --model Tongyi-MAI/Z-Image-Turbo --devices 0
```

It prints:

```sh
docker run -d --name sglang-diffusion-xpu \
    --device /dev/dri \
    -v /dev/dri/by-path:/dev/dri/by-path:ro \
    --group-add "$(getent group render | cut -d: -f3)" \
    --ipc=host \
    -p 30000:30000 \
    -e ZE_AFFINITY_MASK=0 \
    -e HF_TOKEN \
    -e HTTP_PROXY -e HTTPS_PROXY -e NO_PROXY \
    -e http_proxy -e https_proxy -e no_proxy \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    lmsysorg/sglang:v0.5.23-xpu \
    sglang serve --model-path Tongyi-MAI/Z-Image-Turbo --host 0.0.0.0 --port 30000 --num-gpus 1
```

Run the printed `docker run` itself, verbatim, as its own shell command. Do
not save it to a file and run that: inline, the flags and the container name
stay visible to the user and in the session log.

Video on two cards, from checkpoints already on disk:

```sh
bash scripts/emit_launch.sh --model Wan-AI--Wan2.2-T2V-A14B-Diffusers \
    --model-dir /path/to/checkpoints --devices 0,1 --tp 2 -- --vae-tiling
```

Useful options: `--model-dir DIR` (mount local checkpoints read-only at
`/models`), `--offline` (`HF_HUB_OFFLINE=1`), `--cache-dit` (step caching for
20+ step schedules such as FLUX.1-dev and Wan2.2 at 40 steps), `--image`,
`--port`, `--name`, and `-- <extra serve args>`. For more than one card the
launcher adds `FI_TCP_IFACE=lo`, which **sglang-xpu-run** requires for TP;
the diffusion runs above also served without it.

**Remote code stays off.** The server's `trust_remote_code` defaults to
false, and every diffusers checkpoint in the table above serves that way
(the log shows `"trust_remote_code": false`). `emit_launch.sh` adds
`--trust-remote-code true` only when passed `--trust-remote-code`; ask the
user first and state that it runs arbitrary Python from the model repo.

Gated repositories (FLUX.1-dev, FLUX.1-schnell) need `HF_TOKEN` exported on
the host: the server fetches `model_index.json` from the Hub at startup, and
without a token it exits with `GatedRepoError: 401`. Without a token, serve
a local copy with `--model-dir` (validated), or a complete cached snapshot
with `--offline` (standard Hugging Face behaviour, not exercised here).

Do not use `--rm` on first launches, so logs survive a crashed init.

### 5. Wait for readiness

Poll `/health` in a bounded loop. Each probe is capped, and so is the wait:

```sh
deadline=$(( $(date +%s) + ${READY_TIMEOUT:-1800} ))
until curl -sf --max-time 5 --noproxy '*' http://127.0.0.1:30000/health >/dev/null; do
    [ "$(docker inspect -f '{{.State.Status}}' sglang-diffusion-xpu)" = running ] || { echo "NOT READY: container exited"; break; }
    [ "$(date +%s)" -lt "$deadline" ] || { echo "NOT READY: no healthy /health after ${READY_TIMEOUT:-1800}s"; break; }
    sleep 10
done
curl -sf --max-time 5 --noproxy '*' http://127.0.0.1:30000/v1/models
docker logs sglang-diffusion-xpu 2>&1 | grep -m1 'server_args:' | grep -oE \
    '"(num_gpus|tp_size|sp_degree|ulysses_degree|dit_cpu_offload|text_encoder_cpu_offload|trust_remote_code)": [^,]*'
```

Measured ready times on B70 with weights on local disk: 45 s for FLUX.1-schnell,
140 s for Wan2.2-T2V on 2 cards, 212 s for Z-Image-Turbo from a cold page
cache. A cold Hub download adds its own time; raise `READY_TIMEOUT`.

Report the resolved layout and offload values to the user: they, not the
command line, are what the server runs with. On `NOT READY`, read
`docker logs sglang-diffusion-xpu` for the first error; see
`references/troubleshooting.md`.

### 6. Validate output content, not just HTTP 200

```sh
python3 scripts/smoke_test.py --mode image --steps 8 --guidance 0.0      # Z-Image-Turbo
python3 scripts/smoke_test.py --mode image --size 1024x1024 --steps 4    # FLUX.1-schnell
python3 scripts/smoke_test.py --mode video --timeout 1800                # Wan2.2-T2V
```

The image mode asks for a PNG and decodes it fully, chunk CRCs and pixel rows,
and fails on a flat image: a pass with broken arithmetic returns well-formed
images whose every pixel is 0. The video mode submits a job, polls it to
`completed`, downloads the MP4 and walks its structure: a video track of the
requested size whose sample table lists at least one sample, with every chunk
inside `mdat`. It does not decode frames; open the file to judge them.
Report the printed lines to the user, and open the saved
`smoke_image.png` / `smoke_video.mp4` to check they match the prompt. The
video default is 17 frames at 4 steps to keep the check short, so expect a
coherent but loose match to the prompt. Endpoint details and curl
equivalents: `references/api.md`.

### 7. Verify device placement

```sh
# The cards this container was given, from its own ZE_AFFINITY_MASK.
mask=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' sglang-diffusion-xpu \
    | sed -n 's/^ZE_AFFINITY_MASK=//p')
[ -n "$mask" ] || echo "no ZE_AFFINITY_MASK on the container: every card is visible to it"
for d in $(echo "$mask" | tr ',' ' '); do
    d=${d%%.*}   # a sub-device entry such as 1.0 belongs to card 1
    echo "card $d: $(xpu-smi stats -d "$d" | grep 'GPU Memory Used')"
done
```

Every card in the mask should hold multi-GB memory while the server is up.
Observed, Wan2.2-T2V at TP2 with offload, idle after a request: 9.1 GB on
card 0 and 8.4 GB on card 1, against 42 MiB on an unused card. `xpu-smi`
2.0.0 rejects `dump ... -n 1`; `stats` works on it.

### 8. Stop

```sh
docker stop sglang-diffusion-xpu && docker rm sglang-diffusion-xpu
```

Only for containers this workflow started. Never force-remove. Generated files
also stay inside the container under `/sgl-workspace/outputs` until it is
removed.

## Flag rationales

| Flag | Why |
|---|---|
| `--device /dev/dri` + render group | Intel has no `--gpus`. `--privileged` is not needed (verified on Arc Pro B70, 1 and 2 cards) |
| `-v /dev/dri/by-path:/dev/dri/by-path:ro` | Level Zero and oneCCL find devices through the by-path links |
| `--ipc=host` | Shared memory between the scheduler and the GPU workers |
| `-p 30000:30000` | Publish only the API; the workers talk over in-container localhost |
| `ZE_AFFINITY_MASK` | Picks physical cards; `--num-gpus` must equal the count |
| `--num-gpus N` | The GPU budget; required on every launch, including 1 |
| `--tp-size N` | Shards DiT weights; omit it to let SGLang choose the split |
| `--vae-tiling` | Decodes the VAE in tiles to lower its peak memory; every B70 video measurement used it, and running without it was not tested |
| `FI_TCP_IFACE=lo` | Pins oneCCL to loopback for multi-card runs on one host |
| no `--trust-remote-code` | Off by default; diffusers checkpoints here do not need it |

## Common errors

- `sglang serve: error: unrecognized arguments: --num-gpus 1` → the server did
  not find `model_index.json` and started the LLM parser. The path is wrong,
  the HF snapshot is incomplete (a `refs/main` with no `snapshots/`), or
  `HF_HUB_OFFLINE=1` hid an uncached model.
- `GatedRepoError: 401` on `model_index.json` → export `HF_TOKEN` on the host,
  or serve a local copy with `--model-dir`.
- `UR_RESULT_ERROR_OUT_OF_RESOURCES` on the first request → the layout does
  not fit; Wan2.2-A14B on one 32 GB card always hits it. Add cards with `--tp`.
- An image that decodes but is entirely black → broken arithmetic in the
  checkpoint's precision path, not a client problem. Seen on B70 with MXFP8
  Z-Image-Turbo under vLLM-Omni; `smoke_test.py` fails it.
- `"b64_json": null` with a `url` → the request did not ask for
  `response_format: b64_json`. The URL is relative to the server.
- `torch.xpu.device_count() == 0` in the container → `--device /dev/dri` or the
  render group is missing, or the host UMD is older than the image's; see
  **sglang-xpu-run**.

More, with evidence: `references/troubleshooting.md`.

## What this skill does NOT cover

- Text LLM serving with SGLang → **sglang-xpu-run**.
- vLLM-Omni diffusion, omni chat and TTS → **vllm-omni-xpu-run**.
- Host driver or Docker readiness → **xpu-runtime-preflight**,
  **xpu-system-setup**.
- Throughput or latency benchmarking. `sglang-xpu-bench` targets text
  endpoints; SGLang's own `sglang.multimodal_gen.benchmarks.bench_serving`
  ships in the image but is not validated by this pack.
- Image-to-video (Wan2.2-I2V, Lightning): the API accepts an input reference,
  but it was not validated here.
- VRAM sizing: **model-can-it-fit** covers decoder LLMs and refuses diffusion.

## References

- `references/layouts-and-offload.md`: card layouts, offload, measured latencies, the layouts that failed
- `references/api.md`: endpoints, request fields, curl equivalents, the video job lifecycle
- `references/troubleshooting.md`: errors with evidence, logs to read, env vars
- `scripts/emit_launch.sh`: prints the `docker run`, never executes it
- `scripts/smoke_test.py`: stdlib-only output validator
- Image recipe: <https://github.com/sgl-project/sglang/blob/main/docker/xpu.Dockerfile>, tags <https://hub.docker.com/r/lmsysorg/sglang/tags?name=xpu>
