# Layouts and offload on 32 GB cards

All numbers here are from Intel Arc Pro B70 (32 GB per card), SGLang
`v0.5.22` built from upstream `docker/xpu.Dockerfile`, BF16, one request at a
time. On `lmsysorg/sglang:v0.5.23-xpu` (same torch, diffusers and cache-dit)
the 1- and 2-card image cells in `SKILL.md` resolved the same layouts and
offload choices. "p50" is the median end-to-end latency of a cell, measured
2026-10-22 to 2026-11-04 with SGLang's own client
(`sglang.multimodal_gen.benchmarks.bench_serving`), 1 warmup and 10 measured
requests per image cell, 4 per video cell, 3 fresh server starts per cell
unless marked.

## How SGLang decides the split

`--num-gpus N` sets the world size. What runs on it:

| Flags | What the server resolves | Use it for |
|---|---|---|
| `--num-gpus N` alone | its own choice. Z-Image-Turbo on 2 cards: `ulysses_degree 2`, `sp_degree 2`, `tp_size 1`. CFG models can get CFG parallel | images, when you accept SGLang's pick |
| `--num-gpus N --tp-size N` | weights sharded N ways, `sp_degree 1` | Wan2.2 video; images when you want TP |
| `--num-gpus N --ulysses-degree N`, `--ring-degree`, `--cfg-parallel-size` | the named split | experiments; see the warning below |

`--tp-size` on its own is not enough: the server derives the degrees from
`--num-gpus`, so always pass both. The values it resolved are in the first
`server_args:` log line (`tp_size`, `sp_degree`, `ulysses_degree`,
`ring_degree`, `enable_cfg_parallel`).

## Offload

SGLang's server-args auto-tuner looks at the free memory on the selected cards
and turns component offload on or off by itself. What it chose on B70:

| Model | Cards | `dit_cpu_offload` | `text_encoder_cpu_offload` | Peak per card |
|---|---|---|---|---|
| Z-Image-Turbo | 1 | false (logged: "Disabling component offload ... 31.89 GiB") | true | 21.9 GB |
| FLUX.1-schnell | 1 | true | true | 24.5 GB |
| Wan2.2-T2V-A14B | 2, TP2 | true | true | 25.9 GB |

An offloaded DiT logs `host mmap` or `host pageable` beside its size in the
`Loaded transformer` line. The flags `--dit-cpu-offload`,
`--text-encoder-cpu-offload`, `--vae-cpu-offload` (each `true` or `false`)
override the choice. FLUX.1-schnell at 1 card ran out of memory on 0.5.21
with every offload forced off, so leave them to the tuner unless a run fails.

## Measured p50, images

Seconds per image.

| Model | Cell | 1 card | 2 cards |
|---|---|---|---|
| FLUX.1-dev, cache-dit on | 512, 20 steps | 3.26 | 3.52 (TP2) |
| | 512, 50 steps | 4.94 | 4.63 |
| | 1024, 20 steps | 9.66 | 7.04 |
| | 1024, 50 steps | 15.12 | 10.34 |
| FLUX.1-schnell | 512, 4 steps | 1.95 | 2.63 (TP2) |
| | 512, 8 steps | 2.95 | 3.26 |
| | 1024, 4 steps | 4.43 | 4.04 |
| | 1024, 8 steps | 7.80 | 6.09 |
| SDXL, guidance 7.0 | 512, 20 steps | 2.89 | 4.21 (CFG parallel 2) |
| | 512, 50 steps | 4.64 | 6.23 |
| | 1024, 20 steps | 5.52 | 7.23 |
| | 1024, 50 steps | 11.24 | 12.93 |
| Z-Image-Turbo, guidance 0.0 | 512, 8 steps | 1.29 | 0.83 (TP2) |
| | 512, 20 steps | 3.15 | 1.98 |
| | 1024, 8 steps | 5.32 | 3.45 |
| | 1024, 20 steps | 13.01 | 8.32 |

The first of the 3 server starts of a cell is consistently the slowest; the
spread across starts has a median of 3.4 percent and reached 25 percent on
Z-Image-Turbo at 512 and 8 steps. Warm up with one request at the full step
count before timing anything.

## Measured p50, Wan2.2-T2V-A14B BF16, 40 steps, cache-dit on

`--tp-size` equal to the card count, `--vae-tiling`, DiT and text encoder
offloaded by SGLang.

| Cell | 2 cards (TP2) | 4 cards (TP4) |
|---|---|---|
| 832x480, 81 frames | 360.86 s | 239.01 s |
| 1280x720, 81 frames | not run | 762.68 s (1 server start, 4 of 4 requests completed, peak 25.2 GB a card) |

Mean power, summed over the cards, at 832x480x81: 468 W on 2 cards and 935 W
on 4.

## Layouts that did not work

| Layout | Outcome |
|---|---|
| Wan2.2-T2V-A14B on 1 card | every request failed within 3 s with `UR_RESULT_ERROR_OUT_OF_RESOURCES`; one then hung until the client timed out |
| Wan2.2-T2V CFG parallel 2 x Ulysses 2 with HSDP on 4 cards, no offload (under vLLM-Omni) | every card filled to 31.9 GB; the first request failed out of device memory |
| CFG parallel with VAE patch parallel, 4 cards (under vLLM-Omni) | every rank hung in a collective with the cards idle |
| Ulysses 4 with offload, 4 cards (under vLLM-Omni) | each rank pinned its own host copy of both experts; four copies exhausted 498 GiB of host RAM and the kernel OOM killer stopped a worker |

The last three were measured on vLLM-Omni, not SGLang, while choosing the
video layout. They are listed because the memory arithmetic is the model's,
not the engine's: try `--tp-size` first for Wan2.2 on 32 GB cards.

## cache-dit

`SGLANG_CACHE_DIT_ENABLED=true` (the launcher's `--cache-dit`) turns on
step caching with defaults F1 B0, warmup 4, threshold 0.24. The measurements
above used it for FLUX.1-dev and Wan2.2-T2V and left it off for the 4 and 8
step models and SDXL. It changes the output, so compare images with it on and
off before quoting a speedup.
