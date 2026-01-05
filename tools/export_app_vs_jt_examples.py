#!/usr/bin/env python
"""Export app.py examples for report plotting (Torch baseline vs Jittor mixed-backend).

Goal
- Run the same example cases defined in app.py:get_example()
- Save results into a single "plot directory" with a stable structure:
    <out_root>/torch/<task>/case_<k>/...
    <out_root>/jittor/<task>/case_<k>/...

Notes
- app.py previously launched Gradio on import; we gate the UI under __main__ so this script can
  import app.py safely.
- Torch baseline here calls app.vd_inference.* directly (the exact same inference used by Gradio).
- Jittor side reuses tools/run_jt_app_examples.py to avoid duplicating example definitions.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _normalize_jittor_outputs(raw_root: Path, final_root: Path) -> None:
    """Rearrange outputs from tools/run_jt_app_examples.py into a per-case structure.

    Expected raw layout:
      raw_root/<task>/ex00_0.png, ex00_1.png, ex01.txt, ...

    Final layout:
      final_root/<task>/case_00/outputs/output_0.png
      final_root/<task>/case_00/outputs/output.txt
    """
    _safe_rmtree(final_root)
    _ensure_dir(final_root)

    for task_dir in sorted([p for p in raw_root.iterdir() if p.is_dir()]):
        task = task_dir.name
        for p in sorted(task_dir.iterdir()):
            if not p.is_file():
                continue

            stem = p.stem  # e.g. ex00_1 or ex00
            if not stem.startswith("ex") or len(stem) < 4:
                continue
            case_id = stem[2:4]
            sample_id = None
            if "_" in stem:
                parts = stem.split("_", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    sample_id = int(parts[1])

            case_dir = final_root / task / f"case_{int(case_id):02d}"
            out_dir = case_dir / "outputs"
            _ensure_dir(out_dir)

            if p.suffix.lower() == ".png":
                sid = sample_id if sample_id is not None else 0
                shutil.copy2(str(p), str(out_dir / f"output_{sid}.png"))
            elif p.suffix.lower() == ".txt":
                shutil.copy2(str(p), str(out_dir / "output.txt"))


def _write_jittor_inputs(final_root: Path) -> None:
    """Save the example input images into the normalized jittor folder."""
    # This module is lightweight to import (no model init).
    from tools import run_jt_app_examples as jt_examples

    key_to_task = {
        "Text-to-Image": "t2i",
        "Image-Variation": "i2i",
        "Image-to-Text": "i2t",
        "Text-Variation": "t2t",
        "Dual-Context": "dcg",
        "Triple-Context": "tcg",
        "Multi-Context": "mcg",
    }

    for mode, examples in jt_examples.EXAMPLES.items():
        task = key_to_task.get(mode)
        if not task:
            continue
        for k, raw_args in enumerate(examples):
            coerced_args = [_coerce_example_arg(x) for x in raw_args]
            case_dir = final_root / task / f"case_{k:02d}"
            _ensure_dir(case_dir)
            _save_case_inputs(case_dir, coerced_args)


@dataclass(frozen=True)
class ExportConfig:
    out_root: Path
    modes: Optional[List[str]]

    # Torch baseline
    run_torch: bool
    torch_fp16: bool

    # Jittor runner options
    run_jittor: bool
    conda_env: str
    use_cuda: bool
    jt_torch_device: str
    steps: int
    eta: float
    guidance: float
    n_samples_image: int
    n_samples_text: int
    jt_force_fp32: bool


MODE_TO_TASK = {
    "Text-to-Image": ("t2i", "inference_t2i"),
    "Image-Variation": ("i2i", "inference_i2i"),
    "Image-to-Text": ("i2t", "inference_i2t"),
    "Text-Variation": ("t2t", "inference_t2t"),
    "Dual-Context": ("dcg", "inference_dcg"),
    "Triple-Context": ("tcg", "inference_tcg"),
    "Multi-Context": ("mcg", "inference_mcg"),
}


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _dump_json(path: Path, obj: Any) -> None:
    _ensure_dir(path.parent)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _save_text(path: Path, text: str) -> None:
    _ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _save_image(path: Path, img: Image.Image) -> None:
    _ensure_dir(path.parent)
    img.save(str(path))


def _coerce_example_arg(x: Any) -> Any:
    """Convert example args from app.get_example into python types usable without Gradio.

    - If x is a string pointing to an existing file, load it as a PIL image.
    - Otherwise, return as-is.
    """
    if isinstance(x, str):
        p = Path(x)
        if p.exists() and p.is_file():
            return Image.open(str(p)).convert("RGB")
    return x


def _iter_pil_images(args: Sequence[Any]) -> Iterable[Tuple[int, Image.Image]]:
    for i, a in enumerate(args):
        if isinstance(a, Image.Image):
            yield i, a


def _save_case_inputs(case_dir: Path, args: Sequence[Any]) -> None:
    """Save any PIL images present in the case args."""
    imgs = list(_iter_pil_images(args))
    if not imgs:
        return

    in_dir = case_dir / "inputs"
    _ensure_dir(in_dir)
    for idx, im in imgs:
        _save_image(in_dir / f"arg_{idx:02d}.png", im)


def _save_case_outputs(case_dir: Path, result: Any) -> None:
    """Save outputs from app.vd_inference.* methods."""
    out_dir = case_dir / "outputs"
    _ensure_dir(out_dir)

    # tcg/mcg return (input_gallery, output_gallery)
    if isinstance(result, tuple) and len(result) == 2:
        imin, imout = result
        if isinstance(imin, list):
            for i, im in enumerate(imin):
                if isinstance(im, Image.Image):
                    _save_image(out_dir / f"input_{i}.png", im)
        if isinstance(imout, list):
            for i, im in enumerate(imout):
                if isinstance(im, Image.Image):
                    _save_image(out_dir / f"output_{i}.png", im)
        return

    # t2i/i2i/dcg return list[PIL]
    if isinstance(result, list):
        for i, r in enumerate(result):
            if isinstance(r, Image.Image):
                _save_image(out_dir / f"output_{i}.png", r)
            else:
                _save_text(out_dir / f"output_{i}.txt", str(r))
        return

    # i2t/t2t return a combined string
    if isinstance(result, str):
        _save_text(out_dir / "output.txt", result)
        return

    _save_text(out_dir / "output.txt", str(result))


def run_torch_exports(cfg: ExportConfig) -> None:
    torch_root = cfg.out_root / "torch"
    _safe_rmtree(torch_root)
    _ensure_dir(torch_root)

    # Avoid accidental online downloads during report runs.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import importlib

    app = importlib.import_module("app")

    # Ensure we use the requested fp16 toggle.
    if not cfg.torch_fp16:
        app.vd_inference = app.vd_inference.__class__(which=app.vd_inference.which, fp16=False)

    meta = {
        "which": getattr(app.vd_inference, "which", None),
        "fp16": bool(cfg.torch_fp16),
        "ddim_steps": getattr(app.vd_inference, "ddim_steps", None),
        "ddim_eta": getattr(app.vd_inference, "ddim_eta", None),
        "scale_textto": getattr(app.vd_inference, "scale_textto", None),
        "scale_imgto": getattr(app.vd_inference, "scale_imgto", None),
        "n_sample_image": getattr(app.vd_inference, "n_sample_image", None),
        "n_sample_text": getattr(app.vd_inference, "n_sample_text", None),
        "output_dim": getattr(app.vd_inference, "output_dim", None),
        "use_cuda": getattr(app.vd_inference, "use_cuda", None),
        "export_time": datetime.now().isoformat(),
    }
    _dump_json(torch_root / "_meta.json", meta)

    modes = cfg.modes or list(MODE_TO_TASK.keys())

    for mode in modes:
        if mode not in MODE_TO_TASK:
            raise ValueError(f"Unknown mode '{mode}'. Expected one of: {sorted(MODE_TO_TASK.keys())}")

        task, fn_name = MODE_TO_TASK[mode]
        task_dir = torch_root / task
        _ensure_dir(task_dir)

        cases = app.get_example(mode)
        for k, case in enumerate(cases):
            case_dir = task_dir / f"case_{k:02d}"
            _ensure_dir(case_dir)

            coerced_args = [_coerce_example_arg(x) for x in case]
            _save_case_inputs(case_dir, coerced_args)

            fn = getattr(app.vd_inference, fn_name)
            result = fn(*coerced_args)
            _save_case_outputs(case_dir, result)

            _dump_json(
                case_dir / "case.json",
                {
                    "mode": mode,
                    "task": task,
                    "fn": fn_name,
                    "raw_args": case,
                },
            )


def run_jittor_exports(cfg: ExportConfig) -> None:
    jt_raw = cfg.out_root / "_jittor_raw"
    jt_final = cfg.out_root / "jittor"

    _safe_rmtree(jt_raw)
    _ensure_dir(jt_raw)

    cmd = [
        sys.executable,
        str(Path("tools") / "run_jt_app_examples.py"),
        "--conda-env",
        cfg.conda_env,
        "--steps",
        str(cfg.steps),
        "--eta",
        str(cfg.eta),
        "--guidance",
        str(cfg.guidance),
        "--n-samples-image",
        str(cfg.n_samples_image),
        "--n-samples-text",
        str(cfg.n_samples_text),
        "--torch-device",
        cfg.jt_torch_device,
        "--out-root",
        str(jt_raw),
    ]

    if cfg.use_cuda:
        cmd.append("--use-cuda")
    if cfg.jt_force_fp32:
        cmd.append("--jt-force-fp32")
    if cfg.modes:
        cmd.append("--modes")
        cmd.extend([m.lower() for m in cfg.modes])

    _dump_json(jt_final / "_export_cmd.json", {"cmd": cmd})
    subprocess.check_call(cmd, cwd=str(REPO_ROOT))

    _normalize_jittor_outputs(jt_raw, jt_final)
    _write_jittor_inputs(jt_final)
    _safe_rmtree(jt_raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export app.py examples into a plotting directory (torch vs jt)")
    parser.add_argument(
        "--out-root",
        default=None,
        help="Output root. Default: plot_compare/ (repo root)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        help=(
            "Subset of modes to export. Options: "
            + ", ".join([f'\"{k}\"' for k in MODE_TO_TASK.keys()])
        ),
    )

    parser.add_argument("--skip-torch", action="store_true")
    parser.add_argument("--skip-jittor", action="store_true")
    parser.add_argument("--torch-fp16", action="store_true", default=True)

    parser.add_argument("--conda-env", default="versatile-diffusion")
    parser.add_argument("--use-cuda", action="store_true")
    parser.add_argument("--jt-torch-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--n-samples-image", type=int, default=2)
    parser.add_argument("--n-samples-text", type=int, default=4)
    parser.add_argument("--jt-force-fp32", action="store_true")

    args = parser.parse_args()

    out_root = Path(args.out_root) if args.out_root else (REPO_ROOT / "plot_compare")

    cfg = ExportConfig(
        out_root=out_root,
        modes=list(args.modes) if args.modes else None,
        run_torch=not bool(args.skip_torch),
        torch_fp16=bool(args.torch_fp16),
        run_jittor=not bool(args.skip_jittor),
        conda_env=str(args.conda_env),
        use_cuda=bool(args.use_cuda),
        jt_torch_device=str(args.jt_torch_device),
        steps=int(args.steps),
        eta=float(args.eta),
        guidance=float(args.guidance),
        n_samples_image=int(args.n_samples_image),
        n_samples_text=int(args.n_samples_text),
        jt_force_fp32=bool(args.jt_force_fp32),
    )

    _ensure_dir(cfg.out_root)
    _dump_json(cfg.out_root / "_config.json", asdict(cfg))

    if cfg.run_torch:
        run_torch_exports(cfg)
    if cfg.run_jittor:
        run_jittor_exports(cfg)

    print("\nDone. Plot directory:", cfg.out_root)


if __name__ == "__main__":
    main()
