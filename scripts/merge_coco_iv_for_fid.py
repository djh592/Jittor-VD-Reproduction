#!/usr/bin/env python
"""Merge all IV images under a root into one folder and ensure FID-friendly PNG format.

- Scans immediate subfolders of --src that match iv_* and looks for an images/ child.
- Keeps the original filename (no prefixes) and writes to --out/images.
- Converts to RGB, resizes to 299x299, and saves as PNG for FID-style inputs.

Example:
  python scripts/merge_coco_iv_for_fid.py \
    --src outputs/coco_iv \
    --out outputs/coco_iv/merged_fid
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from PIL import Image


def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def collect_runs(src: Path):
    for child in src.iterdir():
        if child.is_dir() and child.name.startswith("iv_"):
            images_dir = child / "images"
            if images_dir.is_dir():
                yield child.name, images_dir


def main():
    ap = argparse.ArgumentParser(description="Merge IV images for FID (flatten, resize to 299, convert to PNG)")
    ap.add_argument("--src", default="outputs/coco_iv", help="Root folder containing iv_* subfolders")
    ap.add_argument("--out", default="outputs/coco_iv/merged_fid", help="Output root; images go to <out>/images")
    args = ap.parse_args()

    src = Path(args.src)
    out_root = Path(args.out)
    out_images = out_root / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    total = 0
    for _, images_dir in collect_runs(src):
        for img_path in images_dir.rglob("*"):
            if not img_path.is_file() or not is_image_file(img_path):
                continue
            # Keep original filename, change extension to .png
            rel_name = f"{img_path.stem}.png"
            out_path = out_images / rel_name
            if out_path.exists():
                print(f"[WARN] overwrite existing file: {out_path}")
            try:
                with Image.open(img_path) as im:
                    im = im.convert("RGB").resize((299, 299), Image.BILINEAR)
                    im.save(out_path, format="PNG")
                total += 1
            except Exception as e:  # best-effort; continue
                print(f"[WARN] skip {img_path}: {e}")
    print(f"Done. Saved {total} images to {out_images}")


if __name__ == "__main__":
    main()
