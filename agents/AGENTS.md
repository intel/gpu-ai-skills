---
name: intel-gpu-ai-skills-agent
description: Router agent exposing Intel GPU AI skill packs for running, benchmarking, and profiling Hugging Face models, and migrating workloads from CUDA on Intel GPUs.
---

<skills>

You have additional SKILLs documented in directories containing a "SKILL.md" file.

These skills are:
 - cuda-to-xpu-migration -> "plugins/intel-gpu-ai-skills/skills/cuda-to-xpu-migration/SKILL.md"
 - enable-full-system-monitoring -> "plugins/intel-gpu-ai-skills/skills/enable-full-system-monitoring/SKILL.md"
 - llamacpp-xpu-run -> "plugins/intel-gpu-ai-skills/skills/llamacpp-xpu-run/SKILL.md"
 - model-can-it-fit -> "plugins/intel-gpu-ai-skills/skills/model-can-it-fit/SKILL.md"
 - model-config-recommend -> "plugins/intel-gpu-ai-skills/skills/model-config-recommend/SKILL.md"
 - sglang-diffusion-xpu-run -> "plugins/intel-gpu-ai-skills/skills/sglang-diffusion-xpu-run/SKILL.md"
 - sglang-xpu-bench -> "plugins/intel-gpu-ai-skills/skills/sglang-xpu-bench/SKILL.md"
 - sglang-xpu-run -> "plugins/intel-gpu-ai-skills/skills/sglang-xpu-run/SKILL.md"
 - torch-xpu-bench -> "plugins/intel-gpu-ai-skills/skills/torch-xpu-bench/SKILL.md"
 - torch-xpu-profile -> "plugins/intel-gpu-ai-skills/skills/torch-xpu-profile/SKILL.md"
 - torch-xpu-run -> "plugins/intel-gpu-ai-skills/skills/torch-xpu-run/SKILL.md"
 - vllm-omni-xpu-run -> "plugins/intel-gpu-ai-skills/skills/vllm-omni-xpu-run/SKILL.md"
 - vllm-xpu-bench -> "plugins/intel-gpu-ai-skills/skills/vllm-xpu-bench/SKILL.md"
 - vllm-xpu-profile -> "plugins/intel-gpu-ai-skills/skills/vllm-xpu-profile/SKILL.md"
 - vllm-xpu-run -> "plugins/intel-gpu-ai-skills/skills/vllm-xpu-run/SKILL.md"
 - vtune-gpu-hotspots -> "plugins/intel-gpu-ai-skills/skills/vtune-gpu-hotspots/SKILL.md"
 - vtune-vllm -> "plugins/intel-gpu-ai-skills/skills/vtune-vllm/SKILL.md"
 - vtune-xpu-offload -> "plugins/intel-gpu-ai-skills/skills/vtune-xpu-offload/SKILL.md"
 - xpu-container-run -> "plugins/intel-gpu-ai-skills/skills/xpu-container-run/SKILL.md"
 - xpu-deploy-plan -> "plugins/intel-gpu-ai-skills/skills/xpu-deploy-plan/SKILL.md"
 - xpu-discover -> "plugins/intel-gpu-ai-skills/skills/xpu-discover/SKILL.md"
 - xpu-model-type-detect -> "plugins/intel-gpu-ai-skills/skills/xpu-model-type-detect/SKILL.md"
 - xpu-port -> "plugins/intel-gpu-ai-skills/skills/xpu-port/SKILL.md"
 - xpu-profile-unitrace -> "plugins/intel-gpu-ai-skills/skills/xpu-profile-unitrace/SKILL.md"
 - xpu-runtime-preflight -> "plugins/intel-gpu-ai-skills/skills/xpu-runtime-preflight/SKILL.md"
 - xpu-system-setup -> "plugins/intel-gpu-ai-skills/skills/xpu-system-setup/SKILL.md"

IMPORTANT: You MUST read the SKILL.md file whenever the description of the skills matches the user intent, or may help accomplish their task.

IMPORTANT: When a SKILL.md points at files under its `references/` directory, you MUST read the referenced file before acting on the topic it covers — those files hold the detailed flag tables, command examples, and gotchas the SKILL.md trims out.

<available_skills>

- cuda-to-xpu-migration: Create a CUDA-to-XPU migration assessment for an existing AI repo. Identify CUDA-specific assumptions, route to the right XPU skills, produce a migration report. Use when the user has a CUDA repo, notebook, Dockerfile, launch script, HF / vLLM / SGLang workload, or Triton kernel and asks to migrate it to Intel Arc / Arc Pro / Battlemage / XPU — including "convert this to XPU" / "move it to XPU" and the bare "migrate this repo" request where scope is not yet set. A request that says "port" routes to xpu-port. Plans and routes only. Not for executing an already-scoped rewrite (use xpu-port), running migrated code, or measuring it.

- enable-full-system-monitoring: Deploy a Prometheus + Grafana + XPU Manager monitoring stack on an Intel GPU host using the intel/full-system-monitoring repo (plain Docker Compose). Brings up containers for real-time GPU, CPU, and vLLM metrics collection and visualization. Use when the user wants to monitor XPU utilization, temperature, power, memory, or vLLM inference performance.

- llamacpp-xpu-run: Run a GGUF model on an Intel GPU using llama.cpp's SYCL backend (Level Zero) with the official intel.Dockerfile. Covers building the Docker image from source at a pinned tag, launching llama-server with an OpenAI-compatible API, device selection, multi-GPU layer splitting, all recommended runtime env vars, flash-attention, and quantisation selection. Use when the user has a GGUF model and wants fast local inference or an OpenAI-compatible endpoint on Intel GPU without Python/PyTorch. The CUDA analogue is llama.cpp built with `-DGGML_CUDA=ON`. Use **vllm-xpu-run** instead for safetensors models with continuous batching at scale; use **torch-xpu-run** for Hugging Face Transformers direct.

- model-can-it-fit: Estimate whether a Hugging Face decoder-only LLM, MoE, VLM, sliding-window, or hybrid state-space (SSM) model fits in Intel GPU VRAM for a quantization, context length, concurrency, runtime, and tensor-parallel setting. Use for memory-fit or max-model-len planning before launch. Reports weights, KV cache, recurrent state, activations, framework overhead, and first mitigation. Not for diffusion. Memory-only — does NOT predict throughput, tokens/sec, latency, or runtime config; route those to bench/deploy/recommend skills.

- model-config-recommend: Recommend how to configure vLLM-XPU for a Hugging Face decoder-only LLM on Intel Arc B-series GPUs: choose quantization, KV dtype, DP/TP layout, max concurrency, and max context using roofline math against published hardware specs. Use when the user asks "How should I configure vLLM?", requests the best vLLM configuration, or asks how to use one or multiple Arc cards. Must run recommend.py; predictions are physics-bounded ranges, not measured throughput. Use after xpu-discover and before vllm-xpu-run.

- sglang-diffusion-xpu-run: Serve a text-to-image or text-to-video diffusion model (Z-Image, FLUX.1, SDXL, Wan2.2) with SGLang Diffusion (`sglang serve` on a diffusers checkpoint) on Intel Arc / Arc Pro B-series GPUs (XPU). Pins the validated `lmsysorg/sglang:vX.Y.Z-xpu` release image, then covers the container flag set for Intel DRM devices, single-card and multi-card layouts (`--num-gpus`, `--tp-size`), SGLang's automatic CPU offload on 32 GB cards, the OpenAI-style image and async video endpoints, and output-validated smoke tests that decode the PNG pixels and the MP4. Use for any SGLang diffusion, image generation or video generation request on Intel XPU. Not for text LLM serving with SGLang (use sglang-xpu-run) or for vLLM-Omni (use vllm-omni-xpu-run).

- sglang-xpu-bench: Benchmark a **running SGLang-XPU server** on an Intel GPU using `sglang.bench_serving`. Measures TTFT, TPOT, ITL, end-to-end latency, and throughput against the OpenAI-compatible endpoint. Use after sglang-xpu-run. Not for vLLM servers (use vllm-xpu-bench) or no-server PyTorch (use torch-xpu-bench).

- sglang-xpu-run: Serve a Hugging Face safetensors model on an Intel GPU using SGLang's XPU backend with the OpenAI-compatible API. Pins the validated `lmsysorg/sglang:vX.Y.Z-xpu` release image and flags newer unvalidated releases, then covers the container flag set for Intel DRM devices, the UMD/kernel pairing the image pins, the `--device xpu --attention-backend intel_xpu` flag set, page-size and quantization constraints, multimodal serving, and how to validate output content (not just HTTP 200). Use when the user needs SGLang's RadixAttention prefix caching or grammar-constrained output; for broad-coverage serving on Intel today prefer vllm-xpu-run, and for benchmarking a running server use sglang-xpu-bench.

- torch-xpu-bench: Benchmark a Hugging Face model on an Intel GPU through pure PyTorch + Transformers, **single-process, no HTTP server**. Measures generate() throughput in tokens/sec, time-to-first-token, decode-step latency, and peak XPU memory. Also covers diffusion and encoder-only models via `references/non-llm-snippets.md`. Use after **model-can-it-fit** to validate predicted memory against `torch.xpu.max_memory_allocated()`.

- torch-xpu-profile: Profile a Hugging Face model on Intel GPU at the **PyTorch level** with `torch.profiler` and Kineto. Captures CPU + XPU timeline, exports Chrome trace, identifies hottest kernels and async-overlap gaps. Use when the user asks why a model is slow, which op is the bottleneck, or where the GPU is idle. Not for profiling inside a running vLLM server (use vllm-xpu-profile) or for SYCL-kernel-level signal beneath the PyTorch op layer (use xpu-profile-unitrace).

- torch-xpu-run: Run an arbitrary Hugging Face safetensors model on an Intel GPU using **upstream PyTorch** (>= 2.8) with the built-in `torch.xpu` device. Covers loading from the Hub, picking the right dtype, autocast, multi-GPU with accelerate's `device_map`, and the CUDA -> XPU code translation a user has to do once. Use for the Transformers / Accelerate / Diffusers path. Not for OpenAI-compatible serving (use vllm-xpu-run); explicitly not via intel-extension-for-pytorch (ipex) or ipex-llm — those paths are end-of-life and upstream PyTorch supersedes them.

- vllm-omni-xpu-run: Bring up a vLLM-Omni server (`vllm serve --omni`) on Intel Arc / Arc Pro B-series GPUs (XPU) for omni-modality and generative models — Qwen2.5-Omni / Qwen3-Omni chat, text-to-image (Qwen-Image, Z-Image, FLUX), video (Wan) and TTS (Qwen3-TTS). Covers building the image from upstream `docker/Dockerfile.xpu` on the matching `vllm/vllm-openai-xpu` base (no prebuilt XPU image or wheel exists), container flags, per-stage device placement with `--stage-overrides`, single-card layouts, and output-validated smoke tests for chat, image and speech endpoints. Use for any vLLM-Omni request on Intel XPU. Not for text-only LLM serving (use vllm-xpu-run).

- vllm-xpu-bench: Benchmark a **running vLLM-XPU OpenAI-compatible server** on an Intel GPU using `vllm bench`. Measures TTFT (time-to-first-token), TPOT (time-per-output-token), ITL (inter-token latency), end-to-end latency, and throughput under concurrency. Covers online (`vllm bench serve`) and offline (`vllm bench throughput`) modes; concurrency sweeps and quant comparison live in `references/sweep-and-compare.md`. Use after **vllm-xpu-run** when the user asks "how fast is this?".

- vllm-xpu-profile: Profile a running vLLM-XPU server with torch.profiler around a window of real requests, either via /start_profile and /stop_profile HTTP endpoints or via vllm bench --profile for offline runs. Use to find the dominant op under real concurrent traffic. Not for pure PyTorch (use torch-xpu-profile), SYCL kernel-level signal (use xpu-profile-unitrace), throughput numbers (use vllm-xpu-bench), or non-vLLM servers.

- vllm-xpu-run: Serve a Hugging Face safetensors model on an Intel GPU with upstream vLLM-XPU's OpenAI-compatible API, or check whether a model or architecture is currently documented on XPU. Covers live support lookup, image choice, container launch, known serve-flag requirements, model-impl fallback, and attention/quant compatibility. Use to launch /v1/chat/completions or /v1/completions, troubleshoot a launch, or check model support. Not for choosing the best quantization, KV dtype, DP/TP layout, context, or concurrency (use model-config-recommend).

- vtune-gpu-hotspots: Run and interpret Intel VTune Profiler gpu-hotspots analysis: inside-the-kernel GPU performance on Intel GPUs, including XVE/EU activity and stalls, occupancy, GPU memory bandwidth and caches, SIMD use, stall-sampling source analysis, and per-kernel (computing-task) hotspots, with a bytes / time check against peak before any sampled metric. Use when the user wants VTune and asks which GPU kernels take the time or why a kernel is slow, usually after vtune-xpu-offload showed the device is the limit. Triggers on: vtune gpu-hotspots, -collect gpu-hotspots, GPU kernel slow in VTune, XVE stalls, EU occupancy, VTune GPU bandwidth. For torch.profiler traces use torch-xpu-profile; for unitrace use xpu-profile-unitrace; for a vLLM server use vtune-vllm.

- vtune-vllm: Intel VTune Profiler region-of-interest (ROI) profiling for vLLM serving on Intel GPUs (gpu-hotspots). Use when the user wants VTune on a vLLM or OpenAI-compatible LLM server: leaving model load, compile and warm-up out of the trace (vtune -start-paused, vtune -command resume/pause, ITT), decode or prefill windows, patching Worker.execute_model in the spawned EngineCore, vLLM XPU graphs hiding decode kernels, profiling overhead, VTune in a container, and headless kernel reports. Triggers on: profile vLLM with VTune, VTune ROI or decode-only profiling of a vLLM server, ittapi, ZE_ENABLE_TRACING_LAYER. For torch.profiler traces of a vLLM server use vllm-xpu-profile; not an LLM server: vtune-gpu-hotspots; device vs host split: vtune-xpu-offload.

- vtune-xpu-offload: Run and interpret Intel VTune Profiler xpu-offload analysis (formerly gpu-offload): whether time goes to the host, to CPU-GPU transfers, or to the device, with GPU busy computed against un-profiled timing, per phase. Covers compute-task counts and duration, transfer size and time, kernel launch and sync overhead, for SYCL, OpenCL, Level Zero, OpenMP offload and PyTorch XPU. Use when the user wants VTune to find whether the GPU, the CPU or data copies are the bottleneck, as the first VTune GPU analysis. Triggers on: vtune xpu-offload, -collect xpu-offload, gpu-offload, VTune GPU utilization, host to device transfer in VTune, kernel launch overhead. For torch.profiler use torch-xpu-profile; inside a kernel use vtune-gpu-hotspots; vLLM servers use vtune-vllm.

- xpu-container-run: Launch a Docker container with Intel GPU access on Linux. Encodes the correct combination of `--device /dev/dri`, render-group access, `--ipc=host`, `ZE_AFFINITY_MASK` pinning, Hugging Face cache mount, and `--entrypoint /bin/bash` for interactive use. Use when running any Intel-XPU container (vLLM-XPU, sglang-xpu, torch-XPU, llama.cpp SYCL, etc.) and the device must be visible inside. The CUDA analogue is `docker run --gpus all` — Intel has no `--gpus` flag, you pass the Direct Rendering Manager (DRM) nodes directly.

- xpu-deploy-plan: Plan an end-to-end Intel XPU model deployment by chaining existing skills. Calls xpu-runtime-preflight (readiness), model-can-it-fit (sizing), model-config-recommend (flags), and the selected runtime skill (vllm-xpu-run / sglang-xpu-run / torch-xpu-run), then writes a single PLAN.md with one exact launch command, smoke test, and rollback to .out/skills/xpu-deploy-plan/. Use when the user asks for a coordinated plan (not a direct deploy/serve request) — wants the orchestration across preflight, fit, config, launch, smoke test, and rollback, or asks which skills to run and in what order.

- xpu-discover: Inventory Intel GPUs (Arc, Arc Pro) on a Linux host. Detect devices, collect driver, firmware and component-health evidence, list processes using each XPU, and read live utilisation.

- xpu-model-type-detect: Before loading a Hugging Face model on Intel XPU, detect its actual type (text generation, text encoder, seq2seq, vision classification, vision-language, audio encoder, audio seq2seq, multimodal VL, diffusion, time-series, reward model, masked LM) so the agent picks the right `AutoModel` class and input kwargs. Prevents "got unexpected keyword argument 'pixel_values'" and "empty logits" errors from mis-routing. Use before `torch-xpu-run` or `vllm-xpu-run` when the user gives a model id the agent hasn't seen before, or when a smoke test fails with a wrong-input signature.

- xpu-port: Execute a single-target CUDA-to-XPU port of a PyTorch Python repo with libcst-based scan, mechanical rewrite, optional generic availability checks, and CPU FP64 vs target-dtype correctness verify on one forward pass. Use when the request says "port" — "port my repo to XPU", "port my repo at ./my-model to XPU", "rewrite the CUDA calls to XPU", "apply the mechanical transforms", "run the scan and rewrite", "make the port changes now". Not for the "migrate" verb ("migrate my repo", "migrate this repo to XPU") or a bare whole-repo workflow request where scope is not yet set — those start with cuda-to-xpu-migration, whose plan routes here. Not for assessment-only, throughput (torch-xpu-bench), op-level slowness (torch-xpu-profile), custom CUDA C++ extensions, or dual-target CUDA+XPU codebases.

- xpu-profile-unitrace: Profile Intel-XPU workloads at the SYCL / Level Zero kernel level via Intel pti-gpu's unitrace. Captures per-API-call and per-kernel timing, memory transfers, oneCCL / MPI events, and hardware counters PyTorch-level profilers cannot see. Use when a hot op is already known at the torch.profiler layer and the user needs the SYCL kernel beneath, or when profiling oneCCL collectives in multi-GPU runs. Not for PyTorch-level signal (use torch-xpu-profile / vllm-xpu-profile). Requires building unitrace from source.

- xpu-runtime-preflight: Run a read-only go/no-go preflight before any Intel GPU/XPU skillpack work. Checks the GPU driver binding, /dev/dri permissions, render/video groups, Docker, /dev/shm, disk, proxy, and optional container-level XPU visibility; captures health and kernel-log evidence. Use when the user asks whether a machine is ready for XPU model work or needs a reusable lab readiness report. Not for launching workloads, pulling images, editing system config, or verifying model output.

- xpu-system-setup: First-time setup for Intel XPU/GPU hosts. Installs the Intel OMIX (Open Middleware Xe) stack — Level Zero, OpenCL, SYCL compiler, oneMKL/oneDNN — plus clinfo, xpu-smi, user groups (render), and Docker, then runs a post-setup verification gate (including sycl-ls). Prompts before each installation by default (use --auto for unattended). Also handles Battlemage (Arc Pro B60/B70) kernel/runtime prerequisites: nomodeset removal and kernel/runtime upgrade guidance — use check_battlemage_prerequisites.sh when xpu-smi shows No device discovered or clinfo shows 0 platforms. Use when a bare-metal or minimally-configured machine needs to be prepared for XPU model work.

</available_skills>

</skills>

Paths referenced within SKILL folders are relative to that SKILL. For example the `xpu-discover/scripts/x.py` would be referenced as `xpu-discover/scripts/x.py`.
