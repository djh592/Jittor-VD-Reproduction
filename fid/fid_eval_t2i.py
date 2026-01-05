import argparse
import csv
import os
from typing import List, Tuple, Optional

import numpy as np
from PIL import Image, ImageFile
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.models import Inception_V3_Weights, inception_v3

def is_image_ok(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()  # lightweight integrity check
        return True
    except Exception as e:  # pragma: no cover - best-effort guard
        print(f"[WARN] corrupt image skipped: {path} ({e})")
        return False


ImageFile.LOAD_TRUNCATED_IMAGES = True


class ImagePathDataset(Dataset):
    def __init__(self, paths: List[str], transform: transforms.Compose):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        img = Image.open(path).convert("RGB")
        return self.transform(img)


def load_paths(csv_path: str, gen_dir: str, limit: Optional[int] = None) -> Tuple[List[str], List[str], List[str]]:
    real_paths: List[str] = []
    gen_paths: List[str] = []
    missing: List[str] = []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = row.get("idx")
            real = row.get("img_path")
            if idx is None or real is None:
                continue
            gen = os.path.join(gen_dir, f"{idx}_0.png")
            if not os.path.exists(real):
                missing.append(f"real:{real}")
                continue
            if not is_image_ok(real):
                missing.append(f"real_corrupt:{real}")
                continue
            if not is_image_ok(gen):
                missing.append(f"gen_corrupt:{gen}")
                continue
            if not os.path.exists(gen):
                missing.append(f"gen:{gen}")
                continue
            real_paths.append(real)
            gen_paths.append(gen)
            if limit is not None and len(real_paths) >= limit:
                break

    return real_paths, gen_paths, missing


def build_inception(device: torch.device) -> nn.Module:
    weights = Inception_V3_Weights.IMAGENET1K_V1
    # torchvision>=0.17 expects aux_logits=True for inception_v3; keep True and drop heads.
    model = inception_v3(weights=weights, aux_logits=True)
    model.dropout = nn.Identity()
    model.fc = nn.Identity()
    if hasattr(model, "AuxLogits"):
        model.AuxLogits = nn.Identity()
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    # Use resize-to-299 without center crop to align with common FID preprocessing.
    meta = getattr(weights, "meta", {}) or {}
    mean = meta.get("mean", (0.485, 0.456, 0.406))
    std = meta.get("std", (0.229, 0.224, 0.225))
    transform = transforms.Compose(
        [
            transforms.Resize((299, 299), interpolation=InterpolationMode.BILINEAR, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return model, transform


def get_features(paths: List[str], model: nn.Module, transform: transforms.Compose, device: torch.device, batch_size: int, num_workers: int) -> np.ndarray:
    dataset = ImagePathDataset(paths, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")

    feats = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            feats.append(out.cpu())
    feats_tensor = torch.cat(feats, dim=0)
    return feats_tensor.numpy()


def matrix_sqrt(mat: np.ndarray) -> np.ndarray:
    sym = (mat + mat.T) * 0.5
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    sqrt_eigvals = np.sqrt(eigvals)
    return (eigvecs * sqrt_eigvals) @ eigvecs.T


def fid_score(mu_r: np.ndarray, sigma_r: np.ndarray, mu_g: np.ndarray, sigma_g: np.ndarray) -> float:
    diff = mu_r - mu_g
    covmean = matrix_sqrt(sigma_r @ sigma_g)
    fid = diff.dot(diff) + np.trace(sigma_r + sigma_g - 2.0 * covmean)
    return float(np.real(fid))


def compute_stats(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def main():
    parser = argparse.ArgumentParser(description="Compute FID across one or more CSV/gen-dir pairs (tolerates partial generations).")
    parser.add_argument("--csv", required=True, nargs="+", help="One or more captions_val2017_part_XXX.csv files")
    parser.add_argument("--gen-dir", required=True, nargs="+", help="Matching directories with generated images named <idx>_0.png")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="cpu or cuda (auto if not set)")
    parser.add_argument("--limit", type=int, default=None, help="Use at most N pairs in total (after merging)")
    parser.add_argument("--min-pairs", type=int, default=1, help="Require at least this many valid pairs")
    parser.add_argument("--out", default="fid/fid_score.txt", help="Where to save the FID score")
    args = parser.parse_args()

    if len(args.csv) != len(args.gen_dir):
        raise ValueError("--csv and --gen-dir must have the same number of entries")

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    all_real: List[str] = []
    all_gen: List[str] = []
    total_missing = 0

    for csv_path, gen_dir in zip(args.csv, args.gen_dir):
        remaining = None
        if args.limit is not None:
            remaining = max(args.limit - len(all_real), 0)
            if remaining == 0:
                break
        r, g, missing = load_paths(csv_path, gen_dir, limit=remaining)
        all_real.extend(r)
        all_gen.extend(g)
        total_missing += len(missing)
        print(f"Loaded {len(r)} pairs from {csv_path} | missing {len(missing)}")
        if missing:
            preview = ", ".join(missing[:5])
            suffix = " ..." if len(missing) > 5 else ""
            print(f"  missing samples: {preview}{suffix}")

    if len(all_real) < args.min_pairs:
        raise RuntimeError(f"Only found {len(all_real)} valid pairs (< min_pairs={args.min_pairs}); check inputs.")

    print(f"Total pairs used: {len(all_real)}; total missing: {total_missing}")

    model, transform = build_inception(device)

    print("Extracting real features...")
    real_features = get_features(all_real, model, transform, device, args.batch_size, args.num_workers)
    print("Extracting generated features...")
    gen_features = get_features(all_gen, model, transform, device, args.batch_size, args.num_workers)

    mu_r, sigma_r = compute_stats(real_features)
    mu_g, sigma_g = compute_stats(gen_features)

    fid = fid_score(mu_r, sigma_r, mu_g, sigma_g)
    print(f"FID: {fid:.4f}")

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"FID: {fid:.4f}\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
