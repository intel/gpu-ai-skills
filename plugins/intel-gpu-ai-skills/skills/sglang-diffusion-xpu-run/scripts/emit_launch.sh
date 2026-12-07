#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Emit a `docker run` command that serves a diffusion model with SGLang
# Diffusion (`sglang serve` on a diffusers checkpoint) on Intel XPU.
# Prints the command only; nothing is executed. Notes go to stderr so stdout
# stays a pasteable command.
#
# The lmsysorg/sglang XPU image has no entrypoint, so the command after the
# image name is `sglang serve ...` in full.

set -uo pipefail

model=""
image="${SGLANG_XPU_IMAGE:-lmsysorg/sglang:v0.5.23-xpu}"
devices="0"
tp=""
port=30000
name="sglang-diffusion-xpu"
model_dir=""
trust_remote_code=0
privileged=0
cache_dit=0
offline=0

# The default is emitted verbatim so $HOME expands on the host at run time.
# A caller-supplied --hf-cache never takes this path: it goes through
# check_path below, which refuses anything the shell could interpret.
hf_cache_default='$HOME/.cache/huggingface'
hf_cache=""

usage() {
    cat <<'EOF'
usage: emit_launch.sh --model MODEL [options] [-- extra sglang serve args]

MODEL is a Hugging Face id (org/name), or with --model-dir the name of a
checkpoint directory inside that host directory.

Options:
  --image NAME[:TAG]   SGLang XPU image (default: $SGLANG_XPU_IMAGE or
                       lmsysorg/sglang:v0.5.23-xpu, the validated release)
  --devices LIST       Physical XPU ids exposed via ZE_AFFINITY_MASK, e.g. 0 or
                       0,1 (default: 0). Sets --num-gpus to the count.
  --tp N               Shard the DiT weights N ways (--tp-size N). Without it,
                       SGLang picks the split for --num-gpus itself (Ulysses
                       sequence parallel for Z-Image on 2 cards). Use it for
                       Wan2.2 video on 2 or more cards.
  --port N             API port inside and outside the container (default: 30000)
  --name NAME          Container name (default: sglang-diffusion-xpu)
  --model-dir DIR      Host directory holding diffusers checkpoints, absolute
                       path; mounted read-only at /models, and MODEL is served
                       from /models/MODEL
  --hf-cache DIR       Host Hugging Face cache, absolute path
                       (default: $HOME/.cache/huggingface)
  --offline            Set HF_HUB_OFFLINE=1: serve from the cache without
                       contacting the Hub. The snapshot must be complete.
  --cache-dit          Set SGLANG_CACHE_DIT_ENABLED=true (step caching; for
                       20+ step schedules, not 4 to 8 step distilled models)
  --trust-remote-code  Add --trust-remote-code true (runs code from the model
                       repo). Off by default; the diffusers checkpoints this
                       skill covers do not need it.
  --privileged         Add --privileged (fallback only; not needed on Arc Pro B70)
  -h, --help           Show this help
EOF
}

die() {
    printf '%s\n' "$1" >&2
    usage >&2
    exit 2
}

note() {
    printf '# note: %s\n' "$1" >&2
}

check_token() {
    case "$2" in
        '')
            die "$1 must not be empty"
            ;;
        *[!A-Za-z0-9._:/@-]*)
            die "$1 contains unsupported characters (allowed: alphanumerics . _ : / @ -): $2"
            ;;
    esac
}

# Host paths land inside a double-quoted -v argument of the emitted command.
# Rather than escape what the shell would interpret there, refuse it, and
# require an absolute path, which Docker needs for a bind mount anyway. ':' is
# excluded because it delimits the mount spec.
check_path() {
    case "$2" in
        '')
            die "$1 must not be empty"
            ;;
        /*)
            ;;
        *)
            die "$1 must be an absolute path: $2"
            ;;
    esac
    case "$2" in
        *[!A-Za-z0-9._/-]*)
            die "$1 contains unsupported characters (allowed: alphanumerics . _ / -): $2"
            ;;
    esac
}

need_value() {
    [ "$#" -ge 2 ] || die "$1 requires a value"
}

extra=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --model) need_value "$@"; model=$2; shift 2 ;;
        --image) need_value "$@"; image=$2; shift 2 ;;
        --devices) need_value "$@"; devices=$2; shift 2 ;;
        --tp) need_value "$@"; tp=$2; shift 2 ;;
        --port) need_value "$@"; port=$2; shift 2 ;;
        --name) need_value "$@"; name=$2; shift 2 ;;
        --model-dir) need_value "$@"; model_dir=$2; shift 2 ;;
        --hf-cache) need_value "$@"; hf_cache=$2; shift 2 ;;
        --offline) offline=1; shift ;;
        --cache-dit) cache_dit=1; shift ;;
        --trust-remote-code) trust_remote_code=1; shift ;;
        --privileged) privileged=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; extra=("$@"); break ;;
        *) die "unknown option: $1" ;;
    esac
done

[ -n "$model" ] || die "--model is required"
check_token --model "$model"
check_token --image "$image"
check_token --name "$name"

case "$devices" in
    ''|*[!0-9,]*|,*|*,|*,,*) die "--devices must be a comma-separated list of card ids, e.g. 0 or 0,1: $devices" ;;
esac
num_gpus=$(printf '%s\n' "$devices" | tr ',' '\n' | wc -l | tr -d ' ')
dups=$(printf '%s\n' "$devices" | tr ',' '\n' | sort | uniq -d)
[ -z "$dups" ] || die "--devices lists a card twice: $devices"

case "$port" in
    ''|*[!0-9]*) die "--port must be a number: $port" ;;
esac
[ "$port" -ge 1 ] && [ "$port" -le 65535 ] || die "--port out of range: $port"

if [ -n "$tp" ]; then
    case "$tp" in
        ''|*[!0-9]*|0) die "--tp must be a positive integer: $tp" ;;
    esac
    [ "$tp" -le "$num_gpus" ] || die "--tp $tp exceeds the $num_gpus card(s) in --devices $devices"
    [ $((num_gpus % tp)) -eq 0 ] || die "--tp $tp must divide the card count $num_gpus"
fi

if [ -n "$model_dir" ]; then
    check_path --model-dir "$model_dir"
    case "$model" in
        */*) die "with --model-dir, --model is a directory name inside it, not an org/name id: $model" ;;
    esac
    model_path="/models/$model"
else
    model_path="$model"
    case "$model" in
        */*) ;;
        *) note "$model has no org/ prefix; pass --model-dir if it is a local checkpoint directory" ;;
    esac
fi

if [ -n "$hf_cache" ]; then
    check_path --hf-cache "$hf_cache"
    hf_mount="$hf_cache"
else
    hf_mount="$hf_cache_default"
fi

if [ "$num_gpus" -gt 1 ] && [ -z "$tp" ]; then
    note "no --tp: SGLang chooses how to split $num_gpus cards (check tp_size/sp_degree in the server_args log line); add --tp $num_gpus for Wan2.2 video"
fi

render_gid='"$(getent group render | cut -d: -f3)"'

lines=()
lines+=("docker run -d --name $name")
[ "$privileged" = 1 ] && lines+=("--privileged")
lines+=("--device /dev/dri")
lines+=("-v /dev/dri/by-path:/dev/dri/by-path:ro")
lines+=("--group-add $render_gid")
lines+=("--ipc=host")
lines+=("-p $port:$port")
lines+=("-e ZE_AFFINITY_MASK=$devices")
# oneCCL's TCP fallback can bind an interface the ranks never reach; loopback
# is right for every rank on one host (see the sglang-xpu-run skill).
[ "$num_gpus" -gt 1 ] && lines+=("-e FI_TCP_IFACE=lo")
[ "$cache_dit" = 1 ] && lines+=("-e SGLANG_CACHE_DIT_ENABLED=true")
[ "$offline" = 1 ] && lines+=("-e HF_HUB_OFFLINE=1")
lines+=("-e HF_TOKEN")
lines+=("-e HTTP_PROXY -e HTTPS_PROXY -e NO_PROXY")
lines+=("-e http_proxy -e https_proxy -e no_proxy")
lines+=("-v \"$hf_mount:/root/.cache/huggingface\"")
[ -n "$model_dir" ] && lines+=("-v \"$model_dir:/models:ro\"")
lines+=("$image")

serve="sglang serve --model-path $model_path --host 0.0.0.0 --port $port --num-gpus $num_gpus"
[ -n "$tp" ] && serve="$serve --tp-size $tp"
[ "$trust_remote_code" = 1 ] && serve="$serve --trust-remote-code true"
for arg in "${extra[@]+"${extra[@]}"}"; do
    case "$arg" in
        *[!A-Za-z0-9._:/@=,{}\"-]*) die "extra serve argument contains unsupported characters: $arg" ;;
    esac
    case "$arg" in
        *\"*|*{*) serve="$serve '$arg'" ;;
        *) serve="$serve $arg" ;;
    esac
done
lines+=("$serve")

last=$((${#lines[@]} - 1))
for i in "${!lines[@]}"; do
    if [ "$i" -eq 0 ]; then
        printf '%s' "${lines[$i]}"
    else
        printf '    %s' "${lines[$i]}"
    fi
    if [ "$i" -lt "$last" ]; then printf ' \\\n'; else printf '\n'; fi
done
