# SGLang Diffusion HTTP API

Routes registered by `sglang.multimodal_gen.runtime.entrypoints.http_server`
in `v0.5.22` and `v0.5.23`, as used on Intel XPU (the image routes were re-checked on `v0.5.23`). Port 30000 is the launcher's default.

| Route | Use |
|---|---|
| `GET /health` | `{"status":"ok"}` once the workers are up; the readiness signal |
| `GET /v1/models` | one entry; `id` is the `--model-path`, plus `task_type`, `num_gpus`, `dit_precision`, `pipeline_name` |
| `POST /v1/images/generations` | text to image, synchronous |
| `POST /v1/images/edits` | image editing, for pipelines that support it (not validated here) |
| `GET /v1/images/<id>/content` | the file behind a `url` response |
| `POST /v1/videos` | submit a video job; returns at once with `status: queued` |
| `GET /v1/videos/<id>` | job status: `queued`, then `completed` or `failed`, with `progress` |
| `GET /v1/videos/<id>/content` | the MP4, `Content-Type: video/mp4` |

## Images

```sh
curl -s --noproxy '*' --max-time 600 http://127.0.0.1:30000/v1/images/generations \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"a red apple on a wooden table, studio photo","size":"512x512",
         "num_inference_steps":8,"guidance_scale":0.0,"seed":42,
         "response_format":"b64_json","output_format":"png"}' \
  | python3 -c 'import sys,json,base64; d=json.load(sys.stdin); open("out.png","wb").write(base64.b64decode(d["data"][0]["b64_json"])); print(d["inference_time_s"], d["peak_memory_mb"])'
```

Request fields worth knowing: `size` (`WIDTHxHEIGHT`, or `width` and
`height`), `num_inference_steps`, `guidance_scale`, `negative_prompt`, `seed`
(an int, or a list for `n` > 1), `n`.

Two defaults surprise clients:

- `response_format` defaults to `url`, and the `url` is relative to the server
  (`/v1/images/<id>/content`) with `b64_json: null`. Ask for `b64_json` to get
  the payload inline.
- The output is **JPEG** unless `output_format` is set: a b64 payload starting
  `\xff\xd8\xff` is not a corrupt PNG. Ask for `png` when you validate pixels.

The response also carries `inference_time_s` (server-side generation time)
and `peak_memory_mb`. Observed on B70, Z-Image-Turbo at 512x512 and 8 steps:
`inference_time_s` 1.71, `peak_memory_mb` 21920.

Model-specific values used for the B70 measurements: Z-Image-Turbo
`guidance_scale` 0.0; FLUX.1 3.5; SDXL 7.0 so classifier-free guidance runs.

## Video

```sh
ID=$(curl -s --noproxy '*' --max-time 60 http://127.0.0.1:30000/v1/videos \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"a red apple rolling slowly across a wooden table","width":832,"height":480,
         "num_frames":17,"num_inference_steps":4,"seed":42,"fps":16}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
deadline=$(( $(date +%s) + 1800 ))
until curl -s --noproxy '*' --max-time 10 http://127.0.0.1:30000/v1/videos/$ID \
        | grep -qE '"status":"(completed|failed)"'; do
    [ "$(date +%s)" -lt "$deadline" ] || { echo "video job still running after 1800s"; break; }
    sleep 10
done
curl -s --noproxy '*' http://127.0.0.1:30000/v1/videos/$ID | head -c 600; echo
curl -s --noproxy '*' -o out.mp4 http://127.0.0.1:30000/v1/videos/$ID/content
```

`num_frames` is 4k+1 for Wan2.2 (17, 33, 49, 81). Observed on B70, Wan2.2-T2V
on 2 cards at TP2 with the request above: `completed` after 30 s,
`inference_time_s` 21.2, `peak_memory_mb` 25922, an 85 KB MP4 of 17 frames
at 832x480 and 16 fps. The production cell, 832x480x81 at 40 steps, took
361 s on 2 cards.

A `completed` status is not proof of a video: download the content and check
it, which is what `smoke_test.py --mode video` does.

## Outputs on disk

Every generated file is also written inside the container under
`/sgl-workspace/outputs/<id>.<ext>`, and `file_path` in the response names it.
They go away with the container.
