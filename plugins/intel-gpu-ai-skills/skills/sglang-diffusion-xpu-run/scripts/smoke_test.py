#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Output-validated smoke test for a running SGLang Diffusion server.

HTTP 200 is not proof of a working diffusion pipeline. A pass with broken
arithmetic returns a well-formed image whose every pixel is 0, and a video job
can report `completed` with a file that holds no frames. Each mode below
decodes the payload and checks it.

Modes:
  image  POST /v1/images/generations with response_format=b64_json and
         output_format=png. The PNG is fully decoded: chunk CRCs, inflated
         size, and the pixel rows themselves, which must not be one flat value.
  video  POST /v1/videos, poll GET /v1/videos/<id> until it completes or
         fails, then GET /v1/videos/<id>/content. The MP4 must carry ftyp,
         a video track of the requested size with at least one sample in its
         sample table, and those samples must lie inside an mdat box and add
         up to a non-trivial size. Frames are not decoded (no codec in the
         standard library).

Prints "SMOKE TEST PASS" and exits 0 only when every requested mode passes.
Standard library only, so it runs on the host without extra installs.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

# Local server: never route through a corporate proxy picked up from env.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(base: str, path: str, payload: dict | None, timeout: float) -> bytes:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode(errors="replace")[:500]
        except (OSError, http.client.HTTPException) as read_exc:
            body = f"<error body unreadable: {type(read_exc).__name__}: {read_exc}>"
        raise RuntimeError(f"{path} -> HTTP {exc.code}: {body}") from exc
    except http.client.HTTPException as exc:
        # IncompleteRead (connection closed before Content-Length bytes) and
        # other protocol errors are not OSError; normalise them so the caller
        # prints a clean [FAIL] and goes on to the next mode.
        raise RuntimeError(f"{path} -> {type(exc).__name__}: {exc}") from exc


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def png_decode(raw: bytes) -> tuple[int, int, int, bytes]:
    """Width, height, channels and unfiltered pixel bytes of a PNG.

    IHDR is near the front and IEND at the end, so neither proves the pixels
    in between are readable. Walk every chunk, check its CRC, inflate the image
    data, check it holds exactly the rows the header promises, and undo the
    per-row filters so the pixel values themselves can be inspected. Only
    8-bit, non-interlaced, non-palette images are decoded, which is what the
    server emits; any other encoding is refused rather than passed unchecked,
    since a black 16-bit or interlaced image would otherwise skip the flatness
    check.
    """
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        kind = "JPEG" if raw[:3] == b"\xff\xd8\xff" else "not PNG"
        raise RuntimeError(f"image is {kind} (first bytes {raw[:8]!r}); "
                           "was output_format=png honoured?")
    pos, ihdr, idat = 8, None, []
    while True:
        if pos + 12 > len(raw):
            raise RuntimeError(f"PNG truncated: {len(raw)} bytes, no IEND end-of-image chunk")
        length, tag = struct.unpack(">I4s", raw[pos:pos + 8])
        end = pos + 12 + length
        if end > len(raw):
            raise RuntimeError(f"PNG truncated: {len(raw)} bytes, inside a {tag!r} chunk")
        body = raw[pos + 8:end - 4]
        if zlib.crc32(tag + body) & 0xFFFFFFFF != struct.unpack(">I", raw[end - 4:end])[0]:
            raise RuntimeError(f"PNG {tag!r} chunk fails its CRC check")
        if tag == b"IHDR":
            ihdr = body
        elif tag == b"IDAT":
            idat.append(body)
        elif tag == b"IEND":
            break
        pos = end
    if ihdr is None or len(ihdr) != 13:
        raise RuntimeError("PNG has no valid IHDR chunk")
    w, h, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", ihdr)
    try:
        data = zlib.decompress(b"".join(idat))
    except zlib.error as exc:
        raise RuntimeError(f"PNG image data does not decompress: {exc}") from exc
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color)
    if not channels or depth != 8 or interlace:
        raise RuntimeError(f"unsupported PNG encoding (color type {color}, bit depth {depth}, "
                           f"interlace {interlace}): only 8-bit non-interlaced grey/RGB(A) pixels "
                           "can be checked, so the image content cannot be validated")
    stride = w * channels
    if len(data) != h * (1 + stride):
        raise RuntimeError(f"PNG image data is {len(data)} bytes, expected {h * (1 + stride)} for {w}x{h}")
    bpp = channels
    out = bytearray(h * stride)
    prev = bytearray(stride)
    for y in range(h):
        ftype = data[y * (stride + 1)]
        line = bytearray(data[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if ftype == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                upleft = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, prev[i], upleft)) & 0xFF
        elif ftype != 0:
            raise RuntimeError(f"PNG row {y} has unknown filter type {ftype}")
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return w, h, channels, bytes(out)


def pixel_stats(pixels: bytes, channels: int) -> tuple[float, float]:
    """Mean over the colour channels and the largest per-channel standard
    deviation, each over a strided sample of pixels.

    Each colour channel is measured on its own and alpha is left out: sampling
    the interleaved bytes with a stride that is a multiple of the channel count
    sees one channel only, and a constant alpha of 255 next to black RGB would
    look like variation. The image counts as flat only if every colour channel
    is flat.
    """
    colour = channels - 1 if channels in (2, 4) else channels
    step = max(1, len(pixels) // channels // 200000)
    means, stds = [], []
    for c in range(colour):
        sample = pixels[c::channels][::step]
        n = len(sample)
        mean = sum(sample) / n
        means.append(mean)
        stds.append((sum((v - mean) ** 2 for v in sample) / n) ** 0.5)
    return sum(means) / colour, max(stds)


def served_model(base: str, timeout: float) -> str:
    models = json.loads(request(base, "/v1/models", None, timeout))
    ids = [m.get("id") for m in models.get("data", [])]
    if not ids:
        raise RuntimeError(f"/v1/models returned no models: {models}")
    return ids[0]


def size_of(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", text)
    if not m:
        raise ValueError(f"--size must be WIDTHxHEIGHT: {text}")
    return int(m.group(1)), int(m.group(2))


def check_image(base, model, args, out: Path) -> str:
    width, height = size_of(args.size)
    payload = {
        "model": model,
        "prompt": args.prompt,
        "size": args.size,
        "n": 1,
        "seed": args.seed,
        "response_format": "b64_json",
        "output_format": "png",
    }
    if args.steps is not None:
        payload["num_inference_steps"] = args.steps
    if args.guidance is not None:
        payload["guidance_scale"] = args.guidance
    body = json.loads(request(base, "/v1/images/generations", payload, args.timeout))
    data = (body.get("data") or [{}])[0].get("b64_json")
    if not data:
        raise RuntimeError(f"no data[0].b64_json: {json.dumps(body)[:500]}")
    raw = base64.b64decode(data)
    w, h, channels, pixels = png_decode(raw)
    if (w, h) != (width, height):
        raise RuntimeError(f"image dimensions {w}x{h} do not match requested {args.size}")
    path = out / "smoke_image.png"
    path.write_bytes(raw)
    detail = f"image: {w}x{h}, {len(raw)} bytes -> {path}"
    mean, std = pixel_stats(pixels, channels)
    detail += f"; pixel mean {mean:.1f} std {std:.1f}"
    if std < args.min_pixel_std:
        raise RuntimeError(f"image is flat (pixel std {std:.2f} < {args.min_pixel_std}, "
                           f"mean {mean:.1f}); a black or blank image is not a valid output. {detail}")
    secs = body.get("inference_time_s")
    if isinstance(secs, (int, float)):
        detail += f"; inference_time_s {secs:.2f}"
    return detail


def mp4_boxes(raw: bytes, start: int = 0, end: int | None = None) -> list[tuple[bytes, int, int]]:
    """(type, payload start, payload end) of each box in raw[start:end];
    refuses a box that runs past its parent."""
    end = len(raw) if end is None else end
    boxes, pos = [], start
    while pos + 8 <= end:
        size, kind = struct.unpack(">I4s", raw[pos:pos + 8])
        header = 8
        if size == 1:
            if pos + 16 > end:
                raise RuntimeError(f"MP4 truncated in the {kind!r} box header")
            size = struct.unpack(">Q", raw[pos + 8:pos + 16])[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            raise RuntimeError(f"MP4 truncated: {kind!r} box declares {size} bytes at offset {pos}, "
                               f"file is {len(raw)}")
        boxes.append((kind, pos + header, pos + size))
        pos += size
    return boxes


def _child(raw: bytes, parent: tuple[bytes, int, int], kind: bytes) -> tuple[bytes, int, int] | None:
    return next((b for b in mp4_boxes(raw, parent[1], parent[2]) if b[0] == kind), None)


def _path(raw: bytes, parent, *kinds: bytes):
    for kind in kinds:
        parent = _child(raw, parent, kind) if parent else None
    return parent


def mp4_video_track(raw: bytes) -> dict:
    """The first video track of a non-fragmented MP4: codec, size, sample
    count and total sample bytes, after checking that every chunk offset and
    the samples it holds lie inside an mdat box.

    Box presence alone proves nothing: an empty moov next to a padded mdat has
    every top-level box and no frames. This walks moov/trak/mdia (hdlr must
    say 'vide') down to the sample table (stsd, stsz, stco/co64).
    """
    top = mp4_boxes(raw)
    kinds = [b[0] for b in top]
    if b"ftyp" not in kinds:
        raise RuntimeError(f"video is not MP4 (first bytes {raw[:12]!r})")
    moov = next((b for b in top if b[0] == b"moov"), None)
    if moov is None:
        raise RuntimeError("MP4 has no moov box: the writer did not finish")
    mdats = [(b[1], b[2]) for b in top if b[0] == b"mdat"]
    for trak in (b for b in mp4_boxes(raw, moov[1], moov[2]) if b[0] == b"trak"):
        hdlr = _path(raw, trak, b"mdia", b"hdlr")
        if not hdlr or hdlr[2] - hdlr[1] < 12 or raw[hdlr[1] + 8:hdlr[1] + 12] != b"vide":
            continue
        stbl = _path(raw, trak, b"mdia", b"minf", b"stbl")
        stsd = stbl and _child(raw, stbl, b"stsd")
        stsz = stbl and _child(raw, stbl, b"stsz")
        stsc = stbl and _child(raw, stbl, b"stsc")
        stco = stbl and (_child(raw, stbl, b"stco") or _child(raw, stbl, b"co64"))
        if not (stsd and stsz and stsc and stco):
            raise RuntimeError("MP4 video track has no sample table (stsd/stsz/stsc/stco missing)")
        # stsd: version+flags, entry_count, then a visual sample entry whose
        # width and height sit 24 bytes into its payload.
        if stsd[2] - stsd[1] < 8 + 8 + 28 or struct.unpack(">I", raw[stsd[1] + 4:stsd[1] + 8])[0] < 1:
            raise RuntimeError("MP4 video track has no sample description")
        entry = stsd[1] + 8
        codec = raw[entry + 4:entry + 8].decode("latin-1")
        width, height = struct.unpack(">HH", raw[entry + 8 + 24:entry + 8 + 28])
        # stsz: version+flags, sample_size, sample_count[, sizes].
        if stsz[2] - stsz[1] < 12:
            raise RuntimeError("MP4 stsz box is truncated")
        fixed, count = struct.unpack(">II", raw[stsz[1] + 4:stsz[1] + 12])
        if count == 0:
            raise RuntimeError("MP4 video track has 0 samples: no frames")
        if fixed:
            sizes = [fixed] * count
        else:
            if stsz[2] - stsz[1] < 12 + 4 * count:
                raise RuntimeError("MP4 stsz box is shorter than its sample count")
            sizes = list(struct.unpack(f">{count}I", raw[stsz[1] + 12:stsz[1] + 12 + 4 * count]))
        total = sum(sizes)
        wide = stco[0] == b"co64"
        n = struct.unpack(">I", raw[stco[1] + 4:stco[1] + 8])[0]
        width_b = 8 if wide else 4
        if n == 0 or stco[2] - stco[1] < 8 + width_b * n:
            raise RuntimeError("MP4 video track has no chunk offsets")
        offsets = struct.unpack(f">{n}{'Q' if wide else 'I'}", raw[stco[1] + 8:stco[1] + 8 + width_b * n])
        # stsc: version+flags, entry_count, then (first_chunk, samples_per_chunk,
        # sample_description_index) runs; a run lasts until the next first_chunk.
        m = struct.unpack(">I", raw[stsc[1] + 4:stsc[1] + 8])[0]
        if m == 0 or stsc[2] - stsc[1] < 8 + 12 * m:
            raise RuntimeError("MP4 video track has no sample-to-chunk table")
        runs = [struct.unpack(">III", raw[stsc[1] + 8 + 12 * i:stsc[1] + 20 + 12 * i])[:2] for i in range(m)]
        if runs[0][0] != 1 or any(b[0] <= a[0] for a, b in zip(runs, runs[1:])):
            raise RuntimeError("MP4 sample-to-chunk table is not ordered from chunk 1")
        # Each chunk's whole byte range, its first sample to its last, must sit
        # inside one mdat: a valid start offset says nothing about where the
        # chunk's samples end.
        sample, r = 0, 0
        for chunk, off in enumerate(offsets, start=1):
            while r + 1 < m and runs[r + 1][0] <= chunk:
                r += 1
            per = runs[r][1]
            if sample + per > count:
                raise RuntimeError(f"MP4 chunk {chunk} needs samples {sample + 1}-{sample + per}, "
                                   f"but the track has {count}")
            end = off + sum(sizes[sample:sample + per])
            if not any(lo <= off and end <= hi for lo, hi in mdats):
                raise RuntimeError(f"MP4 chunk {chunk} spans bytes {off}-{end}, outside every mdat box")
            sample += per
        if sample != count:
            raise RuntimeError(f"MP4 chunks hold {sample} samples, but stsz lists {count}")
        return {"codec": codec, "width": width, "height": height, "samples": count, "bytes": total}
    raise RuntimeError("MP4 has no video track (no trak with a 'vide' handler)")


def check_video(base, model, args, out: Path) -> str:
    width, height = size_of(args.video_size)
    payload = {
        "model": model,
        "prompt": args.video_prompt,
        "width": width,
        "height": height,
        "num_frames": args.num_frames,
        "seed": args.seed,
    }
    if args.fps is not None:
        payload["fps"] = args.fps
    if args.video_steps is not None:
        payload["num_inference_steps"] = args.video_steps
    if args.guidance is not None:
        payload["guidance_scale"] = args.guidance
    job = json.loads(request(base, "/v1/videos", payload, 60))
    vid = job.get("id")
    if not vid:
        raise RuntimeError(f"/v1/videos returned no job id: {json.dumps(job)[:500]}")
    deadline = time.monotonic() + args.timeout
    status = job.get("status")
    while status not in ("completed", "failed"):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"video job {vid} still {status!r} after {args.timeout:.0f}s")
        time.sleep(args.poll)
        job = json.loads(request(base, f"/v1/videos/{vid}", None, 30))
        status = job.get("status")
    if status == "failed":
        raise RuntimeError(f"video job {vid} failed: {json.dumps(job.get('error'))[:500]}")
    raw = request(base, f"/v1/videos/{vid}/content", None, 120)
    track = mp4_video_track(raw)
    if (track["width"], track["height"]) != (width, height):
        raise RuntimeError(f"video track is {track['width']}x{track['height']}, requested {args.video_size}")
    if track["bytes"] < args.min_video_bytes:
        raise RuntimeError(f"MP4 video samples hold {track['bytes']} bytes "
                           f"(min {args.min_video_bytes}); no real frames")
    path = out / "smoke_video.mp4"
    path.write_bytes(raw)
    detail = (f"video: {width}x{height}x{args.num_frames}, {len(raw)} bytes, {track['codec']} track with "
              f"{track['samples']} samples ({track['bytes']} bytes) -> {path}")
    secs = job.get("inference_time_s")
    if isinstance(secs, (int, float)):
        detail += f"; inference_time_s {secs:.2f}"
    return detail


CHECKS = {"image": check_image, "video": check_video}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--mode", action="append", choices=sorted(CHECKS), required=True,
                   help="repeat to run several checks")
    p.add_argument("--model", help="model id; defaults to the first id in /v1/models")
    p.add_argument("--prompt", default="A red apple on a wooden table, studio photo")
    p.add_argument("--size", default="512x512", help="image WIDTHxHEIGHT")
    p.add_argument("--steps", type=int, help="image num_inference_steps (model default if unset)")
    p.add_argument("--guidance", type=float,
                   help="guidance_scale; 0.0 for Z-Image-Turbo, model default if unset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-pixel-std", type=float, default=2.0,
                   help="minimum pixel standard deviation; below it the image counts as blank")
    p.add_argument("--video-prompt", default="A red apple rolling slowly across a wooden table")
    p.add_argument("--video-size", default="832x480", help="video WIDTHxHEIGHT")
    p.add_argument("--num-frames", type=int, default=17, help="4k+1 for Wan2.2")
    p.add_argument("--video-steps", type=int, default=4,
                   help="video num_inference_steps; low keeps the smoke test short")
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--min-video-bytes", type=int, default=10000,
                   help="minimum total bytes of the video track's samples")
    p.add_argument("--poll", type=float, default=5.0, help="seconds between video job polls")
    p.add_argument("--timeout", type=float, default=900.0,
                   help="per-request timeout, and the video job deadline, in seconds")
    p.add_argument("--wait", type=float, default=0.0,
                   help="seconds to poll /health before testing (0 = no wait)")
    p.add_argument("--out", default=".", help="directory for decoded image/video artifacts")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = args.base_url

    deadline = time.monotonic() + args.wait
    while True:
        try:
            request(base, "/health", None, 10)
            break
        except (OSError, RuntimeError) as exc:
            if time.monotonic() >= deadline:
                print(f"SMOKE TEST FAIL: /health not ready: {exc}")
                return 1
            time.sleep(5)

    try:
        model = args.model or served_model(base, 30)
        print(f"model: {model}")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"SMOKE TEST FAIL: /v1/models: {exc}")
        return 1
    failed = False
    for mode in args.mode:
        t0 = time.monotonic()
        try:
            detail = CHECKS[mode](base, model, args, out)
            print(f"[PASS] {mode} ({time.monotonic() - t0:.1f}s) {detail}")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError,
                AttributeError, IndexError, struct.error) as exc:
            # A malformed or truncated payload must read as a clean [FAIL]
            # line, never a traceback: the point of this script is to judge
            # the server's output, and a crash judges nothing.
            failed = True
            print(f"[FAIL] {mode} ({time.monotonic() - t0:.1f}s) {type(exc).__name__}: {exc}")
    print("SMOKE TEST FAIL" if failed else "SMOKE TEST PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
