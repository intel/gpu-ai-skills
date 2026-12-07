#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# CPU-only regression checks for the sglang-diffusion-xpu-run helper scripts.
# No Docker, GPU, or network: emit_launch.sh only prints, and smoke_test.py
# talks to a stub server on 127.0.0.1. The remote-code default and opt-in of
# emit_launch.sh are held by tests/secure-config.sh with the other launchers.

set -euo pipefail

cd "$(dirname "$0")/.."

skill=plugins/intel-gpu-ai-skills/skills/sglang-diffusion-xpu-run
emit_launch="$skill/scripts/emit_launch.sh"
smoke="$skill/scripts/smoke_test.py"

tmpdir=$(mktemp -d)
stub_pid=""
cleanup() {
    if [ -n "$stub_pid" ]; then kill "$stub_pid" 2>/dev/null || true; fi
    rm -rf "$tmpdir"
}
trap cleanup EXIT

fail() {
    printf 'FAIL %s\n' "$1" >&2
    if [ -n "${2:-}" ] && [ -f "$2" ]; then sed 's/^/  | /' "$2" >&2; fi
    exit 1
}
has()   { grep -qF -- "$2" "$1" || fail "$3: missing '$2'" "$1"; }
hasnt() { if grep -qF -- "$2" "$1"; then fail "$3: unexpected '$2'" "$1"; fi; }
# expect_exit WANT OUTFILE CMD...  (stdout+stderr -> OUTFILE)
expect_exit() {
    local want=$1 out=$2 got=0
    shift 2
    "$@" >"$out" 2>&1 || got=$?
    [ "$got" = "$want" ] || fail "exit $got, want $want: $*" "$out"
}

# ---------------------------------------------------------------- emit_launch
out="$tmpdir/launch.out"
err="$tmpdir/launch.err"

# Single card, Hub id: the validated minimal flag set.
bash "$emit_launch" --model Tongyi-MAI/Z-Image-Turbo >"$out" 2>"$err" || fail "single card" "$err"
has "$out" "docker run -d --name sglang-diffusion-xpu" "single card"
has "$out" "--device /dev/dri" "single card"
has "$out" "-v /dev/dri/by-path:/dev/dri/by-path:ro" "single card"
has "$out" '--group-add "$(getent group render | cut -d: -f3)"' "single card"
has "$out" "--ipc=host" "single card"
has "$out" "-p 30000:30000" "single card"
has "$out" "-e ZE_AFFINITY_MASK=0" "single card"
has "$out" '-v "$HOME/.cache/huggingface:/root/.cache/huggingface"' "single card"
has "$out" "lmsysorg/sglang:v0.5.23-xpu" "single card"
has "$out" "sglang serve --model-path Tongyi-MAI/Z-Image-Turbo --host 0.0.0.0 --port 30000 --num-gpus 1" "single card"
hasnt "$out" "--privileged" "single card"
hasnt "$out" "--gpus" "single card"
hasnt "$out" "--rm" "single card"
hasnt "$out" "FI_TCP_IFACE" "single card"
hasnt "$out" "--tp-size" "single card"
hasnt "$out" "remote-code" "single card"
bash -n "$out" || fail "single card: emitted command does not parse" "$out"
# Notes go to stderr only, so stdout stays a pasteable command.
hasnt "$out" "# note:" "single card"

# Two cards with TP and local checkpoints: the validated Wan2.2 video launch.
bash "$emit_launch" --model Wan-AI--Wan2.2-T2V-A14B-Diffusers --model-dir /srv/diffusion \
    --devices 0,1 --tp 2 -- --vae-tiling >"$out" 2>"$err" || fail "tp2 video" "$err"
has "$out" "-e ZE_AFFINITY_MASK=0,1" "tp2 video"
has "$out" "-e FI_TCP_IFACE=lo" "tp2 video"
has "$out" '-v "/srv/diffusion:/models:ro"' "tp2 video"
has "$out" "--model-path /models/Wan-AI--Wan2.2-T2V-A14B-Diffusers" "tp2 video"
has "$out" "--num-gpus 2 --tp-size 2 --vae-tiling" "tp2 video"
bash -n "$out" || fail "tp2 video: emitted command does not parse" "$out"

# Two cards without --tp: SGLang picks the split, and the launcher says so.
bash "$emit_launch" --model Tongyi-MAI/Z-Image-Turbo --devices 2,3 >"$out" 2>"$err" || fail "auto split" "$err"
has "$out" "--num-gpus 2" "auto split"
hasnt "$out" "--tp-size" "auto split"
has "$err" "SGLang chooses how to split 2 cards" "auto split"

# Opt-in flags.
bash "$emit_launch" --model Tongyi-MAI/Z-Image-Turbo --cache-dit --offline --privileged \
    --port 30123 --name my-diffusion --image local/sglang-xpu:v0.5.22 \
    --hf-cache /srv/hf_cache >"$out" 2>"$err" || fail "opt-ins" "$err"
has "$out" "-e SGLANG_CACHE_DIT_ENABLED=true" "opt-ins"
has "$out" "-e HF_HUB_OFFLINE=1" "opt-ins"
has "$out" "--privileged" "opt-ins"
has "$out" "-p 30123:30123" "opt-ins"
has "$out" "--port 30123" "opt-ins"
has "$out" "--name my-diffusion" "opt-ins"
has "$out" "local/sglang-xpu:v0.5.22" "opt-ins"
has "$out" '-v "/srv/hf_cache:/root/.cache/huggingface"' "opt-ins"

# JSON-valued extra args are single-quoted so the shell passes them intact.
bash "$emit_launch" --model Tongyi-MAI/Z-Image-Turbo -- --dit-cpu-offload false >"$out" 2>"$err" \
    || fail "extra args" "$err"
has "$out" "--num-gpus 1 --dit-cpu-offload false" "extra args"

# Refusals: each must exit 2 and print nothing on stdout.
refuse() {
    local label=$1
    shift
    local got=0
    bash "$emit_launch" "$@" >"$out" 2>"$err" || got=$?
    [ "$got" = 2 ] || fail "$label: exit $got, want 2" "$err"
    [ ! -s "$out" ] || fail "$label: printed a command" "$out"
}
refuse "no model"
refuse "tp exceeds cards" --model a/b --devices 0 --tp 2
refuse "tp does not divide" --model a/b --devices 0,1,2 --tp 2
refuse "tp zero" --model a/b --devices 0,1 --tp 0
refuse "duplicate card" --model a/b --devices 0,0
refuse "bad devices" --model a/b --devices 0,,1
refuse "bad port" --model a/b --port 70000
refuse "relative model dir" --model m --model-dir models
refuse "org id with model dir" --model org/m --model-dir /srv/models
refuse "shell in model" --model 'a/b;id'
refuse "shell in hf cache" --model a/b --hf-cache '/srv/$(id)'
refuse "shell in extra arg" --model a/b -- '--x=$(id)'
refuse "missing value" --model
refuse "unknown option" --model a/b --gpus all

# ----------------------------------------------------------------- smoke_test
# Stub server: the first URL path segment selects behaviour, so one process
# serves every scenario (smoke_test.py appends /health, /v1/... to --base-url).
stub="$tmpdir/stub_server.py"
cat >"$stub" <<'PY'
import base64, json, random, struct, sys, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def png(width, height, kind):
    rng = random.Random(0)
    rows = []
    depth, color, interlace = 8, 2, 0
    for y in range(height):
        if kind == "black":
            rows.append(b"\x00" + bytes(width * 3))
        elif kind == "rgbablack":
            # Opaque black RGBA: the constant alpha must not count as variation.
            depth, color = 8, 6
            rows.append(b"\x00" + b"\x00\x00\x00\xff" * width)
        elif kind == "black16":
            # 16-bit black: an encoding the checker cannot decode must fail,
            # not skip the flatness check.
            depth = 16
            rows.append(b"\x00" + bytes(width * 6))
        elif kind == "redflat":
            # Constant red, noisy green and blue: a real image. At 512x512 a
            # stride over the interleaved bytes would see only red.
            rows.append(b"\x00" + b"".join(bytes((128, rng.randrange(256), rng.randrange(256)))
                                            for _ in range(width)))
        elif kind == "interlaced":
            interlace = 1
            rows.append(b"\x00" + bytes(rng.randrange(256) for _ in range(width * 3)))
        elif kind == "paeth":
            # Filter type 4 on every row: the decoder must undo it before the
            # flatness check means anything.
            rows.append(b"\x04" + bytes(rng.randrange(256) for _ in range(width * 3)))
        else:
            rows.append(b"\x00" + bytes(rng.randrange(256) for _ in range(width * 3)))
    raw = b"".join(rows)
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, interlace))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

def box(kind, payload):
    return struct.pack(">I", 8 + len(payload)) + kind + payload

def fullbox(kind, payload):
    return box(kind, b"\x00\x00\x00\x00" + payload)

def mp4(samples=17, sample_bytes=3000, moov=True, handler=b"vide", dims=(832, 480),
        empty_moov=False, offset_shift=0, chunks=1):
    """A non-fragmented MP4 laid out like an ffmpeg one: ftyp, mdat, then a
    moov whose one track's sample table points into the mdat. The payload is
    random bytes, not H.264: smoke_test.py checks structure, not frames."""
    ftyp = box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2avc1mp41")
    mdat = box(b"mdat", random.Random(2).randbytes(samples * sample_bytes))
    if empty_moov:
        mdat = box(b"mdat", bytes(12000))
    out = ftyp + mdat
    if not moov:
        return out
    if empty_moov:
        return out + box(b"moov", b"")
    first = len(ftyp) + 8 + offset_shift
    per = samples // chunks if chunks else 0
    offsets = [first + i * per * sample_bytes for i in range(chunks)]
    visual = (bytes(6) + struct.pack(">H", 1) + bytes(16) + struct.pack(">HH", *dims)
              + struct.pack(">II", 0x480000, 0x480000) + bytes(4) + struct.pack(">H", 1)
              + bytes(32) + struct.pack(">Hh", 24, -1))
    stbl = box(b"stbl",
               fullbox(b"stsd", struct.pack(">I", 1) + box(b"avc1", visual))
               + fullbox(b"stts", struct.pack(">III", 1, samples, 1000))
               + fullbox(b"stsc", struct.pack(">IIII", 1, 1, per, 1))
               + fullbox(b"stsz", struct.pack(">II", 0, samples) + struct.pack(f">{samples}I", *[sample_bytes] * samples))
               + fullbox(b"stco", struct.pack(">I", chunks) + struct.pack(f">{chunks}I", *offsets)))
    hdlr = fullbox(b"hdlr", bytes(4) + handler + bytes(12) + b"Handler\x00")
    trak = box(b"trak", box(b"mdia", hdlr + box(b"minf", stbl)))
    return out + box(b"moov", trak)

MP4 = {
    "nomoov": lambda: mp4(moov=False),
    "tinymdat": lambda: mp4(sample_bytes=6),
    "truncmp4": lambda: mp4()[:-100],
    "emptymoov": lambda: mp4(empty_moov=True),
    "soundonly": lambda: mp4(handler=b"soun"),
    "zerosamples": lambda: mp4(samples=0),
    "wrongdim": lambda: mp4(dims=(416, 240)),
    "badoffset": lambda: mp4(offset_shift=10 ** 6),
    # Starts inside mdat with one byte left: the chunk's 51000 bytes run past it.
    "chunkoverrun": lambda: mp4(offset_shift=50999),
    # The last of 17 one-sample chunks runs one byte past the end of mdat.
    "lastchunkoverrun": lambda: mp4(chunks=17, offset_shift=1),
    # 17 one-sample chunks, all inside mdat: must pass.
    "manychunks": lambda: mp4(chunks=17),
}

class Handler(BaseHTTPRequestHandler):
    polls = {}

    def log_message(self, *args):
        pass

    def reply(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def route(self):
        mode, _, rest = self.path.lstrip("/").partition("/")
        return mode, "/" + rest

    def do_GET(self):
        mode, path = self.route()
        if path == "/health":
            return self.reply(200, {"status": "ok"})
        if path == "/v1/models":
            return self.reply(200, {"object": "list", "data": [{"id": "/models/stub", "task_type": "T2I"}]})
        if path.startswith("/v1/videos/"):
            vid, _, tail = path[len("/v1/videos/"):].partition("/")
            if tail == "content":
                return self.reply(200, MP4.get(mode, mp4)(), "video/mp4")
            n = type(self).polls.get(vid, 0) + 1
            type(self).polls[vid] = n
            if mode == "failedjob":
                return self.reply(200, {"id": vid, "status": "failed", "error": {"message": "UR_RESULT_ERROR_OUT_OF_RESOURCES"}})
            if mode == "stuck" or n < 2:
                return self.reply(200, {"id": vid, "status": "queued", "progress": 0})
            return self.reply(200, {"id": vid, "status": "completed", "progress": 100, "inference_time_s": 21.2})
        self.reply(404, {"error": path})

    def short_reply(self):
        # Content-Length promises more than is sent, then the connection
        # closes: the client sees http.client.IncompleteRead.
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "5000")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b'{"id": "i", "data": [')
        self.wfile.flush()
        self.close_connection = True

    def do_POST(self):
        mode, path = self.route()
        if mode == "shortread":
            return self.short_reply()
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if path == "/v1/images/generations":
            if mode == "error":
                return self.reply(500, {"error": "worker crashed"})
            width, height = map(int, req["size"].split("x"))
            if mode == "wrongsize":
                width, height = width // 2, height // 2
            if mode == "jpeg" or req.get("output_format") != "png":
                blob = b"\xff\xd8\xff\xe0\x00\x10JFIF" + bytes(2000)
            else:
                kinds = ("black", "paeth", "rgbablack", "black16", "redflat", "interlaced")
                kind = mode if mode in kinds else "noise"
                blob = png(width, height, kind)
            if mode == "truncpng":
                blob = blob[:40]
            if mode == "urlonly" or req.get("response_format") != "b64_json":
                return self.reply(200, {"id": "i", "data": [{"b64_json": None, "url": "/v1/images/i/content"}]})
            return self.reply(200, {"id": "i", "data": [{"b64_json": base64.b64encode(blob).decode()}],
                                    "inference_time_s": 1.7, "peak_memory_mb": 21920.0})
        if path == "/v1/videos":
            if mode == "nojob":
                return self.reply(200, {"status": "queued"})
            return self.reply(200, {"id": "v1-" + mode, "object": "video", "status": "queued", "progress": 0})
        self.reply(404, {"error": path})

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
with open(sys.argv[1] + ".tmp", "w") as f:
    f.write(str(server.server_address[1]))
import os; os.replace(sys.argv[1] + ".tmp", sys.argv[1])
server.serve_forever()
PY
portfile="$tmpdir/stub.port"
python3 "$stub" "$portfile" &
stub_pid=$!
for _ in $(seq 1 100); do [ -s "$portfile" ] && break; sleep 0.1; done
[ -s "$portfile" ] || fail "stub server did not start"
base="http://127.0.0.1:$(cat "$portfile")"
art="$tmpdir/artifacts"
sm="$tmpdir/smoke.out"
run_smoke() { python3 "$smoke" --out "$art" --timeout 20 --poll 0.1 --size 64x64 "$@"; }

# Healthy image server: a noisy PNG of the requested size.
expect_exit 0 "$sm" run_smoke --base-url "$base/good" --mode image
has "$sm" "model: /models/stub" "good image"
has "$sm" "[PASS] image" "good image"
has "$sm" "image: 64x64" "good image"
has "$sm" "SMOKE TEST PASS" "good image"
[ -s "$art/smoke_image.png" ] || fail "good image: smoke_image.png not written" "$sm"

# Paeth-filtered rows decode to the same kind of noisy image.
expect_exit 0 "$sm" run_smoke --base-url "$base/paeth" --mode image
has "$sm" "SMOKE TEST PASS" "paeth image"

# The failure shapes an HTTP 200 hides.
expect_exit 1 "$sm" run_smoke --base-url "$base/black" --mode image
has "$sm" "image is flat" "black image"
has "$sm" "SMOKE TEST FAIL" "black image"
expect_exit 1 "$sm" run_smoke --base-url "$base/rgbablack" --mode image
has "$sm" "image is flat" "opaque black rgba"
expect_exit 1 "$sm" run_smoke --base-url "$base/black16" --mode image
has "$sm" "unsupported PNG encoding" "16-bit black"
expect_exit 1 "$sm" run_smoke --base-url "$base/interlaced" --mode image
has "$sm" "unsupported PNG encoding" "interlaced"
# Varying image with one constant channel, at the default size.
expect_exit 0 "$sm" run_smoke --base-url "$base/redflat" --mode image --size 512x512
has "$sm" "SMOKE TEST PASS" "constant red channel"
expect_exit 1 "$sm" run_smoke --base-url "$base/wrongsize" --mode image
has "$sm" "do not match requested 64x64" "wrong size"
expect_exit 1 "$sm" run_smoke --base-url "$base/jpeg" --mode image
has "$sm" "image is JPEG" "jpeg"
expect_exit 1 "$sm" run_smoke --base-url "$base/truncpng" --mode image
has "$sm" "PNG truncated" "truncated png"
expect_exit 1 "$sm" run_smoke --base-url "$base/urlonly" --mode image
has "$sm" "no data[0].b64_json" "url only"
expect_exit 1 "$sm" run_smoke --base-url "$base/error" --mode image
has "$sm" "HTTP 500" "server error"
hasnt "$sm" "Traceback" "server error"

# Video: a job that completes after one poll, with a structurally valid MP4.
expect_exit 0 "$sm" run_smoke --base-url "$base/good" --mode video
has "$sm" "[PASS] video" "good video"
has "$sm" "inference_time_s 21.20" "good video"
has "$sm" "avc1 track with 17 samples (51000 bytes)" "good video"
[ -s "$art/smoke_video.mp4" ] || fail "good video: smoke_video.mp4 not written" "$sm"

expect_exit 1 "$sm" run_smoke --base-url "$base/failedjob" --mode video
has "$sm" "UR_RESULT_ERROR_OUT_OF_RESOURCES" "failed job"
expect_exit 1 "$sm" run_smoke --base-url "$base/nomoov" --mode video
has "$sm" "no moov box" "no moov"
expect_exit 1 "$sm" run_smoke --base-url "$base/tinymdat" --mode video
has "$sm" "no real frames" "tiny mdat"
expect_exit 1 "$sm" run_smoke --base-url "$base/truncmp4" --mode video
has "$sm" "MP4 truncated" "truncated mp4"
expect_exit 1 "$sm" run_smoke --base-url "$base/emptymoov" --mode video
has "$sm" "no video track" "empty moov"
expect_exit 1 "$sm" run_smoke --base-url "$base/soundonly" --mode video
has "$sm" "no video track" "sound-only mp4"
expect_exit 1 "$sm" run_smoke --base-url "$base/zerosamples" --mode video
has "$sm" "0 samples" "zero samples"
expect_exit 1 "$sm" run_smoke --base-url "$base/wrongdim" --mode video
has "$sm" "video track is 416x240, requested 832x480" "wrong video size"
expect_exit 1 "$sm" run_smoke --base-url "$base/badoffset" --mode video
has "$sm" "outside every mdat" "chunk offset outside mdat"
expect_exit 1 "$sm" run_smoke --base-url "$base/chunkoverrun" --mode video
has "$sm" "MP4 chunk 1 spans bytes" "chunk runs past mdat"
expect_exit 1 "$sm" run_smoke --base-url "$base/lastchunkoverrun" --mode video
has "$sm" "MP4 chunk 17 spans bytes" "last chunk runs past mdat"
expect_exit 0 "$sm" run_smoke --base-url "$base/manychunks" --mode video
has "$sm" "avc1 track with 17 samples" "one sample per chunk"
expect_exit 1 "$sm" run_smoke --base-url "$base/nojob" --mode video
has "$sm" "no job id" "no job id"
expect_exit 1 "$sm" python3 "$smoke" --out "$art" --timeout 1 --poll 0.2 --base-url "$base/stuck" --mode video
has "$sm" "still 'queued' after 1s" "stuck job"

# Both modes in one run: one failure fails the run.
expect_exit 1 "$sm" run_smoke --base-url "$base/black" --mode image --mode video
has "$sm" "[PASS] video" "mixed"
has "$sm" "[FAIL] image" "mixed"
has "$sm" "SMOKE TEST FAIL" "mixed"

# Connection closes before Content-Length: a clean [FAIL], and the next
# mode still runs.
expect_exit 1 "$sm" run_smoke --base-url "$base/shortread" --mode image --mode video
has "$sm" "[FAIL] image" "short read"
has "$sm" "IncompleteRead" "short read"
has "$sm" "[FAIL] video" "short read"
hasnt "$sm" "Traceback" "short read"

# No server: a clean failure, not a traceback.
expect_exit 1 "$sm" python3 "$smoke" --base-url "http://127.0.0.1:9" --mode image
has "$sm" "SMOKE TEST FAIL: /health not ready" "no server"
hasnt "$sm" "Traceback" "no server"

printf 'sglang-diffusion-xpu-run: all checks passed\n'
