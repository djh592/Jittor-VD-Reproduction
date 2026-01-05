#!/usr/bin/env python
"""Run all app.py get_example() cases using the mixed-backend Jittor scripts.

This script intentionally does NOT import app.py (it auto-launches Gradio).
Instead, it mirrors the examples defined in app.py:get_example.

Outputs are written under: outputs/jt_app_examples/app_py_examples_<timestamp>/
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


# Mirrors app.py:get_example(mode)
EXAMPLES = {
    "Text-to-Image": [
        [
            "a dream of a village in china, by Caspar David Friedrich, matte painting trending on artstation HQ",
            23,
        ],
        ["a beautiful landscape with mountains and rivers", 20],
    ],
    "Image-Variation": [
        ["assets/demo/reg_example/ghibli.jpg", 0, 0.5, "None", 20],
        ["assets/demo/reg_example/ghibli.jpg", 0.5, 0.5, "None", 20],
        ["assets/demo/reg_example/matisse.jpg", 0, 0, "None", 20],
        ["assets/demo/reg_example/matisse.jpg", 0, 1, "Simple", 20],
        ["assets/demo/reg_example/vermeer.jpg", 0.2, 0.3, "None", 30],
    ],
    "Image-to-Text": [
        ["assets/demo/reg_example/house_by_lake.jpg", 20],
    ],
    "Text-Variation": [
        ["heavy arms gundam penguin mech", 20],
    ],
    "Dual-Context": [
        ["assets/demo/reg_example/benz.jpg", 0.5, "cyberpunk 2077", 0.7, 22],
        [
            "assets/demo/reg_example/ghibli.jpg",
            1,
            "Red maple on a hill in golden Autumn.",
            0.5,
            21,
        ],
    ],
    "Triple-Context": [
        [
            "assets/demo/reg_example/night_light.jpg",
            None,
            1,
            0.5,
            False,
            "assets/demo/reg_example/paris.jpg",
            None,
            0.94,
            0.5,
            False,
            "snow on the street",
            0.4,
            28,
        ],
        [
            "assets/demo/tcg_example/e1i0.jpg",
            None,
            1,
            0.5,
            False,
            "assets/demo/tcg_example/e1i1.jpg",
            None,
            0.94,
            0.5,
            False,
            "a painting of an elegant woman in front of the moon",
            0.2,
            217,
        ],
        [
            "assets/demo/tcg_example/e2i0.jpg",
            None,
            1,
            0.5,
            False,
            "assets/demo/reg_example/paris.jpg",
            None,
            1,
            0.5,
            False,
            "",
            0,
            29,
        ],
        [
            "assets/demo/tcg_example/e0i0.jpg",
            None,
            1,
            0.5,
            False,
            "assets/demo/tcg_example/e0i1.jpg",
            None,
            0.9,
            0.5,
            False,
            "rose blooms on the tree",
            0.2,
            20,
        ],
        [
            "assets/demo/reg_example/ghibli.jpg",
            None,
            1,
            1,
            False,
            "assets/demo/reg_example/space.jpg",
            None,
            0.88,
            0.5,
            False,
            "",
            0,
            20,
        ],
        [
            "assets/demo/reg_example/train.jpg",
            None,
            0.8,
            0.5,
            False,
            "assets/demo/reg_example/matisse.jpg",
            None,
            1,
            1,
            False,
            "",
            0,
            20,
        ],
    ],
    "Multi-Context": [
        [
            "assets/demo/mcg_example/e0i0.jpg",
            None,
            1,
            0.5,
            False,
            "assets/demo/mcg_example/e0i1.jpg",
            None,
            1,
            0.5,
            False,
            "assets/demo/mcg_example/e0i2.jpg",
            None,
            0.86,
            0.5,
            False,
            None,
            None,
            1,
            0.5,
            False,
            "",
            0,
            20,
        ],
    ],
}


def _maybe_repo_rel(p: str) -> str:
    # Runner assumes cwd is repo root.
    return p


def _ensure_exists(path: str) -> None:
    if path == "" or path is None:
        return
    if not Path(path).exists():
        raise FileNotFoundError(path)


def _focus_lvl_to_rank(fcs_lvl: float) -> int:
    """Map app focus slider (0..1) to a small integer rank used by jt_* multicontext scripts.

    The jt multicontext scripts currently take an int rank (not the exact app.py mapping).
    This mapping is only to run the examples; it is not claimed to be numerically identical.
    """

    lvl = max(0.0, min(1.0, float(fcs_lvl)))
    # 0.0 -> 1, 0.5 -> 5, 1.0 -> 9
    return int(round(1 + lvl * 8))


@dataclass
class RunConfig:
    conda_env: str
    use_cuda: bool
    torch_device: str
    steps: int
    eta: float
    guidance: float
    n_samples_image: int
    n_samples_text: int
    jt_force_fp32: bool
    out_root: Path
    only_modes: Optional[List[str]]


def _base_env(cfg: RunConfig) -> dict:
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    if cfg.jt_force_fp32:
        env["JT_FORCE_FP32"] = "1"
    return env


def _run(cmd: Sequence[str], env: dict) -> None:
    print("\n$", " ".join([str(c) for c in cmd]))
    # Run with captured output so we can reliably detect OOM and retry.
    proc = subprocess.run(list(cmd), env=env, text=True, capture_output=True)
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    if proc.returncode == 0:
        return

    err = proc.stderr or ""
    oom_markers = [
        "Unable to alloc cuda device memory",
        "CUDA out of memory",
        "out of memory",
    ]
    if "--use-cuda" in cmd and any(m.lower() in err.lower() for m in oom_markers):
        cmd2 = [c for c in cmd if c != "--use-cuda"]

        # Also force torch-device=cpu for the retry. Otherwise torch may still attempt
        # to initialize CUDA (e.g. in CLIP/Transformers) and fail with OOM.
        if "--torch-device" in cmd2:
            i = cmd2.index("--torch-device")
            if i + 1 < len(cmd2):
                cmd2[i + 1] = "cpu"
        print("\n[warn] CUDA OOM detected; retrying on CPU...")
        print("$", " ".join([str(c) for c in cmd2]))
        proc2 = subprocess.run(list(cmd2), env=env, text=True, capture_output=True)
        if proc2.stdout:
            print(proc2.stdout, end="" if proc2.stdout.endswith("\n") else "\n")
        if proc2.returncode == 0:
            return
        if proc2.stderr:
            print(proc2.stderr, file=sys.stderr)
        raise subprocess.CalledProcessError(proc2.returncode, cmd2)

    if err:
        print(err, file=sys.stderr)
    raise subprocess.CalledProcessError(proc.returncode, list(cmd))


def _conda_prefix(cfg: RunConfig) -> List[str]:
    return ["conda", "run", "-n", cfg.conda_env, "python"]


def run_t2i(cfg: RunConfig) -> None:
    out_dir = cfg.out_root / "t2i"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (prompt, seed) in enumerate(EXAMPLES["Text-to-Image"]):
        out = out_dir / f"ex{idx:02d}.png"
        cmd = (
            _conda_prefix(cfg)
            + [
                "jt_t2i.py",
                "--prompt",
                prompt,
                "--seed",
                str(seed),
                "--size",
                "512",
                "--steps",
                str(cfg.steps),
                "--guidance",
                str(cfg.guidance),
                "--eta",
                str(cfg.eta),
                "--n-samples",
                str(cfg.n_samples_image),
                "--out",
                str(out),
            ]
        )
        if cfg.use_cuda:
            cmd.append("--use-cuda")
        if cfg.torch_device:
            cmd += ["--torch-device", cfg.torch_device]
        _run(cmd, env=_base_env(cfg))


def run_i2i(cfg: RunConfig) -> None:
    out_dir = cfg.out_root / "i2i"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (img, fid, fcs, clr_adj, seed) in enumerate(EXAMPLES["Image-Variation"]):
        img = _maybe_repo_rel(img)
        _ensure_exists(img)
        out = out_dir / f"ex{idx:02d}.png"
        cmd = (
            _conda_prefix(cfg)
            + [
                "jt_i2i.py",
                "--image",
                img,
                "--size",
                "512",
                "--steps",
                str(cfg.steps),
                "--guidance",
                str(cfg.guidance),
                "--eta",
                str(cfg.eta),
                "--seed",
                str(seed),
                "--n-samples",
                str(cfg.n_samples_image),
                "--fid-lvl",
                str(fid),
                "--fcs-lvl",
                str(fcs),
                "--clr-adj",
                str(clr_adj),
                "--out",
                str(out),
            ]
        )
        if cfg.use_cuda:
            cmd.append("--use-cuda")
        if cfg.torch_device:
            cmd += ["--torch-device", cfg.torch_device]
        _run(cmd, env=_base_env(cfg))


def run_i2t(cfg: RunConfig) -> None:
    out_dir = cfg.out_root / "i2t"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (img, seed) in enumerate(EXAMPLES["Image-to-Text"]):
        img = _maybe_repo_rel(img)
        _ensure_exists(img)
        out = out_dir / f"ex{idx:02d}.txt"
        cmd = (
            _conda_prefix(cfg)
            + [
                "jt_i2t.py",
                "--image",
                img,
                "--size",
                "512",
                "--steps",
                str(cfg.steps),
                "--guidance",
                str(cfg.guidance),
                "--eta",
                str(cfg.eta),
                "--seed",
                str(seed),
                "--n-samples",
                str(cfg.n_samples_text),
                "--out",
                str(out),
            ]
        )
        if cfg.use_cuda:
            cmd.append("--use-cuda")
        if cfg.torch_device:
            cmd += ["--torch-device", cfg.torch_device]
        _run(cmd, env=_base_env(cfg))


def run_t2t(cfg: RunConfig) -> None:
    out_dir = cfg.out_root / "t2t"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (text, seed) in enumerate(EXAMPLES["Text-Variation"]):
        out = out_dir / f"ex{idx:02d}.txt"
        cmd = (
            _conda_prefix(cfg)
            + [
                "jt_t2t.py",
                "--text",
                text,
                "--steps",
                str(cfg.steps),
                "--guidance",
                str(cfg.guidance),
                "--eta",
                str(cfg.eta),
                "--seed",
                str(seed),
                "--n-samples",
                str(cfg.n_samples_text),
                "--out",
                str(out),
            ]
        )
        if cfg.use_cuda:
            cmd.append("--use-cuda")
        if cfg.torch_device:
            cmd += ["--torch-device", cfg.torch_device]
        _run(cmd, env=_base_env(cfg))


def run_dcg(cfg: RunConfig) -> None:
    out_dir = cfg.out_root / "dcg"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (img, fcs_lvl, text, tstrength, seed) in enumerate(EXAMPLES["Dual-Context"]):
        img = _maybe_repo_rel(img)
        _ensure_exists(img)
        out = out_dir / f"ex{idx:02d}.png"
        cmd = (
            _conda_prefix(cfg)
            + [
                "jt_dcg.py",
                "--image",
                img,
                "--prompt",
                text,
                "--textstrength",
                str(tstrength),
                "--fcs-lvl",
                str(_focus_lvl_to_rank(float(fcs_lvl))),
                "--steps",
                str(cfg.steps),
                "--guidance",
                str(cfg.guidance),
                "--eta",
                str(cfg.eta),
                "--seed",
                str(seed),
                "--n-samples",
                str(cfg.n_samples_image),
                "--out",
                str(out),
            ]
        )
        if cfg.use_cuda:
            cmd.append("--use-cuda")
        if cfg.torch_device:
            cmd += ["--torch-device", cfg.torch_device]
        _run(cmd, env=_base_env(cfg))


def run_tcg(cfg: RunConfig) -> None:
    out_dir = cfg.out_root / "tcg"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(EXAMPLES["Triple-Context"]):
        (
            img0,
            _imgm0,
            w0,
            f0,
            _mask0,
            img1,
            _imgm1,
            w1,
            f1,
            _mask1,
            text,
            tstrength,
            seed,
        ) = row
        img0 = _maybe_repo_rel(img0)
        img1 = _maybe_repo_rel(img1)
        _ensure_exists(img0)
        _ensure_exists(img1)

        out = out_dir / f"ex{idx:02d}.png"
        cmd = (
            _conda_prefix(cfg)
            + [
                "jt_tcg.py",
                "--image0",
                img0,
                "--weight0",
                str(w0),
                "--fcs0",
                str(_focus_lvl_to_rank(float(f0))),
                "--image1",
                img1,
                "--weight1",
                str(w1),
                "--fcs1",
                str(_focus_lvl_to_rank(float(f1))),
                "--prompt",
                text,
                "--textstrength",
                str(tstrength),
                "--steps",
                str(cfg.steps),
                "--guidance",
                str(cfg.guidance),
                "--eta",
                str(cfg.eta),
                "--seed",
                str(seed),
                "--n-samples",
                str(cfg.n_samples_image),
                "--out",
                str(out),
            ]
        )
        if cfg.use_cuda:
            cmd.append("--use-cuda")
        if cfg.torch_device:
            cmd += ["--torch-device", cfg.torch_device]
        _run(cmd, env=_base_env(cfg))


def run_mcg(cfg: RunConfig) -> None:
    out_dir = cfg.out_root / "mcg"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(EXAMPLES["Multi-Context"]):
        # row: 4*(img, imgm, weight, fcs, use_mask) + text + tstrength + seed
        # Masks are False/None in the shipped example.
        img0, _imgm0, w0, f0, _m0 = row[0:5]
        img1, _imgm1, w1, f1, _m1 = row[5:10]
        img2, _imgm2, w2, f2, _m2 = row[10:15]
        img3, _imgm3, w3, f3, _m3 = row[15:20]
        text, tstrength, seed = row[20:23]

        img0 = _maybe_repo_rel(img0) if img0 else ""
        img1 = _maybe_repo_rel(img1) if img1 else ""
        img2 = _maybe_repo_rel(img2) if img2 else ""
        img3 = _maybe_repo_rel(img3) if img3 else ""

        for p in (img0, img1, img2, img3):
            _ensure_exists(p)

        out = out_dir / f"ex{idx:02d}.png"
        cmd = (
            _conda_prefix(cfg)
            + [
                "jt_mcg.py",
                "--image0",
                img0,
                "--weight0",
                str(w0),
                "--fcs0",
                str(_focus_lvl_to_rank(float(f0))),
                "--image1",
                img1,
                "--weight1",
                str(w1),
                "--fcs1",
                str(_focus_lvl_to_rank(float(f1))),
                "--image2",
                img2,
                "--weight2",
                str(w2),
                "--fcs2",
                str(_focus_lvl_to_rank(float(f2))),
                "--image3",
                img3,
                "--weight3",
                str(w3),
                "--fcs3",
                str(_focus_lvl_to_rank(float(f3))),
                "--prompt",
                text,
                "--textstrength",
                str(tstrength),
                "--steps",
                str(cfg.steps),
                "--guidance",
                str(cfg.guidance),
                "--eta",
                str(cfg.eta),
                "--seed",
                str(seed),
                "--n-samples",
                str(cfg.n_samples_image),
                "--out",
                str(out),
            ]
        )
        if cfg.use_cuda:
            cmd.append("--use-cuda")
        if cfg.torch_device:
            cmd += ["--torch-device", cfg.torch_device]
        _run(cmd, env=_base_env(cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run app.py examples through our Jittor mixed-backend scripts")
    parser.add_argument("--conda-env", default="versatile-diffusion")
    parser.add_argument("--use-cuda", action="store_true")
    parser.add_argument("--torch-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=5, help="DDIM steps (default 5 for speed; use 50 to match app)")
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--n-samples-image", type=int, default=1)
    parser.add_argument("--n-samples-text", type=int, default=4)
    parser.add_argument("--jt-force-fp32", action="store_true", help="Set JT_FORCE_FP32=1")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        help="Subset of modes to run. Options: t2i i2i i2t t2t dcg tcg mcg",
    )
    parser.add_argument(
        "--out-root",
        default=None,
        help="Override output root directory. Default: outputs/jt_app_examples/app_py_examples_<timestamp>",
    )

    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root) if args.out_root else Path("outputs") / "jt_app_examples" / f"app_py_examples_{ts}"

    cfg = RunConfig(
        conda_env=str(args.conda_env),
        use_cuda=bool(args.use_cuda),
        torch_device=str(args.torch_device),
        steps=int(args.steps),
        eta=float(args.eta),
        guidance=float(args.guidance),
        n_samples_image=int(args.n_samples_image),
        n_samples_text=int(args.n_samples_text),
        jt_force_fp32=bool(args.jt_force_fp32),
        out_root=out_root,
        only_modes=[m.lower() for m in args.modes] if args.modes else None,
    )

    print("Output root:", cfg.out_root)

    def want(key: str) -> bool:
        return cfg.only_modes is None or key in cfg.only_modes

    try:
        if want("t2i"):
            run_t2i(cfg)
        if want("i2i"):
            run_i2i(cfg)
        if want("i2t"):
            run_i2t(cfg)
        if want("t2t"):
            run_t2t(cfg)
        if want("dcg"):
            run_dcg(cfg)
        if want("tcg"):
            run_tcg(cfg)
        if want("mcg"):
            run_mcg(cfg)
    except subprocess.CalledProcessError as e:
        print("\nFAILED:", e, file=sys.stderr)
        sys.exit(e.returncode)

    print("\nDone. See:", cfg.out_root)


if __name__ == "__main__":
    main()
