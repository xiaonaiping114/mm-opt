#!/usr/bin/env python3
"""Generate deterministic multimodal benchmark datasets.

Dataset contract:
- 3 independent transports: local_file, http, base64
- 1500 unique images per transport
- every image is 288x256
- 94 request specs per transport: 10 warmup, 20 single, 64 concurrency16
- every request uses 13 unique images
- request text is unique and >= 10k characters
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import string
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TRANSPORTS = ("local_file", "http", "base64")
IMAGE_SIZE = (288, 256)
IMAGES_PER_TRANSPORT = 1500
IMAGES_PER_REQUEST = 13
WARMUP_REQUESTS = 10
SINGLE_REQUESTS = 20
CONCURRENT_REQUESTS = 64
TOTAL_REQUESTS = WARMUP_REQUESTS + SINGLE_REQUESTS + CONCURRENT_REQUESTS
TEXT_TARGET_CHARS = 10_000

PALETTES = {
    "local_file": ((32, 85, 140), (245, 176, 65), (80, 190, 160)),
    "http": ((150, 48, 95), (72, 201, 176), (246, 221, 204)),
    "base64": ((50, 120, 70), (170, 80, 210), (240, 230, 90)),
}


def ensure_clean_dir(path: Path, *, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise SystemExit(
                f"Refusing to overwrite non-empty directory: {path}\n"
                "Pass --overwrite to regenerate it."
            )
        for child in path.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()
            else:
                import shutil
                shutil.rmtree(child)
    path.mkdir(parents=True, exist_ok=True)


def lerp(a: int, b: int, t: float) -> int:
    return int(a + (b - a) * t)


def make_image(transport: str, index: int) -> Image.Image:
    width, height = IMAGE_SIZE
    seed = hashlib.sha256(f"mm-perf::{transport}::{index}".encode()).digest()
    rng = random.Random(int.from_bytes(seed[:8], "big"))
    c1, c2, c3 = PALETTES[transport]

    img = Image.new("RGB", IMAGE_SIZE)
    px = img.load()
    phase_x = rng.randint(0, 255)
    phase_y = rng.randint(0, 255)
    for y in range(height):
        ty = y / max(height - 1, 1)
        for x in range(width):
            tx = x / max(width - 1, 1)
            wave = (math.sin((x + phase_x) / 17.0) + math.cos((y + phase_y) / 23.0)) * 0.5
            mix = max(0.0, min(1.0, (tx * 0.55 + ty * 0.45 + wave * 0.08)))
            r = lerp(c1[0], c2[0], mix)
            g = lerp(c1[1], c2[1], mix)
            b = lerp(c1[2], c2[2], mix)
            if ((x // 16) + (y // 16) + index) % 7 == 0:
                r = (r + c3[0]) // 2
                g = (g + c3[1]) // 2
                b = (b + c3[2]) // 2
            px[x, y] = (r, g, b)

    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Deterministic unique geometry.
    for shape_id in range(9):
        sx = rng.randint(-40, width - 20)
        sy = rng.randint(-40, height - 20)
        ex = sx + rng.randint(35, 120)
        ey = sy + rng.randint(25, 95)
        color = tuple(rng.randint(20, 235) for _ in range(3))
        outline = tuple(255 - v for v in color)
        kind = rng.choice(("rect", "ellipse", "line"))
        if kind == "rect":
            draw.rectangle((sx, sy, ex, ey), outline=outline, fill=color, width=2)
        elif kind == "ellipse":
            draw.ellipse((sx, sy, ex, ey), outline=outline, fill=color, width=2)
        else:
            draw.line((sx, sy, ex, ey), fill=color, width=rng.randint(2, 7))

    # Add transport/index/fingerprint text so every image is visibly unique.
    digest = hashlib.sha1(f"{transport}:{index}".encode()).hexdigest()[:10]
    label = f"{transport[:1].upper()}-{index:04d}-{digest}"
    draw.rectangle((0, 0, width, 22), fill=(250, 250, 250))
    draw.text((6, 5), label, fill=(0, 0, 0), font=font)
    draw.text((width - 86, height - 16), digest[-8:], fill=(255, 255, 255), font=font)
    return img


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_text(transport: str, request_id: int) -> str:
    # Unique, deterministic, and intentionally around 10k chars.
    header = (
        f"Multimodal benchmark request transport={transport} request_id={request_id:04d}. "
        f"All text in this request is unique. "
        f"Unique key={hashlib.sha256(f'{transport}:{request_id}'.encode()).hexdigest()}.\n"
    )
    words = []
    alphabet = string.ascii_lowercase + string.digits
    rng = random.Random(f"text::{transport}::{request_id}")
    line_id = 0
    while len(header) + sum(len(w) + 1 for w in words) < TEXT_TARGET_CHARS + 256:
        token = "".join(rng.choice(alphabet) for _ in range(18))
        words.append(
            f"seg_{transport}_{request_id:04d}_{line_id:04d}_{token} "
            f"marker={request_id * 100000 + line_id};"
        )
        line_id += 1
    text = header + "\n".join(words)
    return text[:TEXT_TARGET_CHARS]


def build_requests(transport: str, image_rel_paths: list[str]) -> list[dict]:
    requests = []
    cursor = 0
    for request_id in range(TOTAL_REQUESTS):
        image_slice = image_rel_paths[cursor: cursor + IMAGES_PER_REQUEST]
        if len(image_slice) != IMAGES_PER_REQUEST:
            raise RuntimeError("not enough images to build request manifest")
        cursor += IMAGES_PER_REQUEST
        if request_id < WARMUP_REQUESTS:
            split = "warmup"
            split_index = request_id
        elif request_id < WARMUP_REQUESTS + SINGLE_REQUESTS:
            split = "single"
            split_index = request_id - WARMUP_REQUESTS
        else:
            split = "concurrency16"
            split_index = request_id - WARMUP_REQUESTS - SINGLE_REQUESTS
        requests.append({
            "request_id": request_id,
            "split": split,
            "split_index": split_index,
            "transport": transport,
            "text": make_text(transport, request_id),
            "images": image_slice,
        })
    return requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/data/xf/datasets/mm_perf_10k_13img")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    ensure_clean_dir(out, overwrite=args.overwrite)

    global_hashes: set[str] = set()
    summary = {
        "root": str(out),
        "image_size": list(IMAGE_SIZE),
        "images_per_transport": IMAGES_PER_TRANSPORT,
        "images_per_request": IMAGES_PER_REQUEST,
        "requests_per_transport": TOTAL_REQUESTS,
        "warmup_requests": WARMUP_REQUESTS,
        "single_requests": SINGLE_REQUESTS,
        "concurrency16_requests": CONCURRENT_REQUESTS,
        "text_target_chars": TEXT_TARGET_CHARS,
        "transports": {},
    }

    for transport in TRANSPORTS:
        tdir = out / transport
        idir = tdir / "images"
        idir.mkdir(parents=True, exist_ok=True)
        image_manifest = []
        image_rel_paths = []
        local_hashes: set[str] = set()
        for index in range(IMAGES_PER_TRANSPORT):
            name = f"{transport}_{index:04d}.jpg"
            rel = f"{transport}/images/{name}"
            path = out / rel
            img = make_image(transport, index)
            img.save(path, format="JPEG", quality=88, optimize=True)
            digest = sha256_file(path)
            if digest in local_hashes or digest in global_hashes:
                raise RuntimeError(f"duplicate image hash detected: {path}")
            local_hashes.add(digest)
            global_hashes.add(digest)
            image_rel_paths.append(rel)
            image_manifest.append({
                "index": index,
                "path": rel,
                "sha256": digest,
                "width": IMAGE_SIZE[0],
                "height": IMAGE_SIZE[1],
            })
            if (index + 1) % 250 == 0:
                print(f"{transport}: generated {index + 1}/{IMAGES_PER_TRANSPORT}", flush=True)

        requests = build_requests(transport, image_rel_paths)
        (tdir / "images_manifest.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in image_manifest),
            encoding="utf-8",
        )
        (tdir / "requests.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in requests),
            encoding="utf-8",
        )
        summary["transports"][transport] = {
            "image_count": len(image_manifest),
            "request_count": len(requests),
            "used_images": TOTAL_REQUESTS * IMAGES_PER_REQUEST,
            "spare_images": IMAGES_PER_TRANSPORT - TOTAL_REQUESTS * IMAGES_PER_REQUEST,
            "image_manifest": f"{transport}/images_manifest.jsonl",
            "request_manifest": f"{transport}/requests.jsonl",
        }

    (out / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
