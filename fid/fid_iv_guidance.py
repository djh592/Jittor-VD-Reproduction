#!/usr/bin/env python
"""Compute FID for IV outputs under multiple guidance scales and plot a line chart.

Defaults assume the paper guidance sweep layout:
outputs/_paper_guidance_sweep/iv/
  g2p5/captions_val2017_part_000/images/*.png
  g2p5/captions_val2017_part_001/images/*.png
  g5/  ...
  g7p5/...

Usage (from repo root):
python fid/fid_iv_guidance.py \
  --root outputs/_paper_guidance_sweep/iv \
  --csv coco_dataset/coco_csv/captions_val2017_part_000.csv coco_dataset/coco_csv/captions_val2017_part_001.csv \
  --n-samples 1
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

# Reuse the evaluator utilities to avoid duplication.
from fid_eval_iv import (
    build_inception,
    compute_stats,
    fid_score,
    get_features,
    load_paths,
)

GUIDANCE_PRESETS = [
    ("g2p5", 2.5),
    ("g5", 5.0),
    ("g7p5", 7.5),
]


def _resolve_gen_dirs(root: str, guidance_tag: str, csv_paths: Sequence[str]) -> List[str]:
    """Map each CSV to its matching generated images directory under a guidance tag."""
    gen_dirs: List[str] = []
    for csv_path in csv_paths:
        part = os.path.splitext(os.path.basename(csv_path))[0]  # e.g., captions_val2017_part_000
        gen_dir = os.path.join(root, guidance_tag, part, "images")
        gen_dirs.append(gen_dir)
    return gen_dirs


def compute_fid_for_guidance(
    *,
    guidance_tag: str,
    csv_paths: Sequence[str],
    gen_dirs: Sequence[str],
    n_samples: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    limit: int | None,
    min_pairs: int,
) -> float:
    all_real: List[str] = []
    all_gen: List[str] = []
    total_missing = 0

    for csv_path, gen_dir in zip(csv_paths, gen_dirs):
        remaining = None
        if limit is not None:
            remaining = max(limit - len(all_real), 0)
            if remaining == 0:
                break

        r, g, missing = load_paths(csv_path, gen_dir, n_samples=n_samples, limit=remaining)
        all_real.extend(r)
        all_gen.extend(g)
        total_missing += len(missing)
        print(f"[{guidance_tag}] Loaded {len(r)} pairs from {csv_path} | missing {len(missing)}")
        if missing:
            preview = ", ".join(missing[:5])
            suffix = " ..." if len(missing) > 5 else ""
            print(f"  missing samples: {preview}{suffix}")

    if len(all_real) < int(min_pairs):
        raise RuntimeError(f"[{guidance_tag}] Only found {len(all_real)} valid pairs (< min_pairs={min_pairs}); check inputs.")

    print(f"[{guidance_tag}] Total pairs used: {len(all_real)}; total missing: {total_missing}")

    model, transform = build_inception(device)

    print(f"[{guidance_tag}] Extracting real features...")
    real_features = get_features(all_real, model, transform, device, batch_size=batch_size, num_workers=num_workers)
    print(f"[{guidance_tag}] Extracting generated features...")
    gen_features = get_features(all_gen, model, transform, device, batch_size=batch_size, num_workers=num_workers)

    mu_r, sigma_r = compute_stats(real_features)
    mu_g, sigma_g = compute_stats(gen_features)

    fid = fid_score(mu_r, sigma_r, mu_g, sigma_g)
    print(f"[{guidance_tag}] FID: {fid:.4f}")
    return float(fid)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute FID for IV guidance sweep (2.5, 5, 7.5) and plot.")
    parser.add_argument(
        "--root",
        default="outputs/_paper_guidance_sweep/iv",
        help="Root directory containing guidance-tagged subfolders (e.g., g2p5, g5, g7p5)",
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        default=[
            "coco_dataset/coco_csv/captions_val2017_part_000.csv",
            "coco_dataset/coco_csv/captions_val2017_part_001.csv",
        ],
        help="One or more COCO CSVs (idx,img_path). Order should match guidance outputs.",
    )
    parser.add_argument("--n-samples", type=int, default=1, help="Variations per idx to expect (k=0..n-1) in images.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="cpu or cuda (auto if not set)")
    parser.add_argument("--limit", type=int, default=None, help="Use at most N pairs total (after merging)")
    parser.add_argument("--min-pairs", type=int, default=1, help="Require at least this many valid pairs")
    parser.add_argument("--out-txt", default="fid/fid_iv_guidance.txt", help="Where to save numeric results")
    parser.add_argument("--out-plot", default="fid/fid_iv_guidance.png", help="Where to save the line plot")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    results: Dict[float, float] = {}

    for guidance_tag, guidance_val in GUIDANCE_PRESETS:
        gen_dirs = _resolve_gen_dirs(args.root, guidance_tag, args.csv)
        fid_val = compute_fid_for_guidance(
            guidance_tag=guidance_tag,
            csv_paths=args.csv,
            gen_dirs=gen_dirs,
            n_samples=int(args.n_samples),
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            device=device,
            limit=args.limit,
            min_pairs=int(args.min_pairs),
        )
        results[float(guidance_val)] = fid_val

    # Save text summary
    out_txt = os.path.abspath(args.out_txt)
    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        for g in sorted(results.keys()):
            f.write(f"guidance={g}: FID={results[g]:.4f}\n")
    print(f"Saved FID summary to {out_txt}")

    # Plot line chart
    guidances = sorted(results.keys())
    fids = [results[g] for g in guidances]

    plt.figure(figsize=(5, 3))
    plt.plot(guidances, fids, marker="o")
    plt.title("IV FID vs Guidance")
    plt.xlabel("Guidance scale")
    plt.ylabel("FID (lower is better)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_plot = os.path.abspath(args.out_plot)
    os.makedirs(os.path.dirname(out_plot), exist_ok=True)
    plt.savefig(out_plot, dpi=200)
    print(f"Saved plot to {out_plot}")


if __name__ == "__main__":
    main()
