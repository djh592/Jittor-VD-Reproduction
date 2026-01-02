#!/usr/bin/env python
"""Compare epsilon (noise pred) between Torch UNet and Jittor UNet.

This isolates whether remaining output drift comes from the UNet forward
or from DDIM schedule/indexing.

Typical usage (safe on VRAM):
  python eps_parity_check.py --prompt "..." --seed 23 --torch-device cpu --jt-cuda --fp16 --t-list 999,500,250,10

Notes:
- Uses HF CLIP text encoder to build context (torch under the hood) via jt adapter.
- Loads UNet weights from pretrained/vd-four-flow-v1-0(.pth) by stripping prefix diffuser.image.
"""

import argparse
import os
from typing import List, Optional


def _truthy(v: Optional[str]) -> bool:
    if v is None:
        return False
    return v in ("1", "true", "True", "yes", "YES")


def _parse_int_list(s: str) -> List[int]:
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _load_unet_state_dict_from_vd_pth(pth_path: str, prefix: str = "diffuser.image."):
    import torch

    sd_full = torch.load(pth_path, map_location="cpu")
    sd = {}
    for k, v in sd_full.items():
        if k.startswith(prefix):
            sd[k[len(prefix) :]] = v
    return sd


def _tensor_stats_np(x, name: str):
    import numpy as np

    x = np.asarray(x)
    return {
        "name": name,
        "shape": tuple(x.shape),
        "dtype": str(x.dtype),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def _print_stats(d):
    print(
        f"[{d['name']}] shape={d['shape']} dtype={d['dtype']} "
        f"mean={d['mean']:.6f} std={d['std']:.6f} min={d['min']:.6f} max={d['max']:.6f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Torch vs Jittor UNet eps parity check")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)

    parser.add_argument("--size", type=int, default=512, help="Image size; latent is size/8")
    parser.add_argument("--batch", type=int, default=1, help="Batch size for eps comparison")

    parser.add_argument("--t-list", default="999,500,250,10", help="Comma-separated timesteps to probe")
    parser.add_argument("--guidance", type=float, default=7.5, help="CFG scale for guided eps stats")

    parser.add_argument("--fp16", action="store_true", help="Use fp16 ckpt + fp16 context for both UNets")
    parser.add_argument("--vd-ckpt", default=None, help="VD ckpt path; defaults to pretrained/vd-four-flow-v1-0(.pth)")

    parser.add_argument("--torch-device", default="cpu", choices=["cpu", "cuda"], help="Device for torch UNet")
    parser.add_argument("--jt-cuda", action="store_true", help="Enable Jittor CUDA")
    parser.add_argument("--lazy", action="store_true", help="Enable Jittor lazy execution")

    parser.add_argument("--offline", action="store_true", default=True, help="Force HF offline")
    parser.add_argument("--online", action="store_true", help="Allow HF downloads")

    args = parser.parse_args()

    if args.online:
        args.offline = False

    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if args.size % 8 != 0:
        raise ValueError("--size must be divisible by 8")

    # Build text context encoder (jt adapter wraps torch HF).
    import numpy as np
    import torch
    import jittor as jt

    if not args.lazy and hasattr(jt.flags, "lazy_execution"):
        jt.flags.lazy_execution = 0
    if args.jt_cuda:
        jt.flags.use_cuda = 1

    if args.torch_device == "cuda" and not torch.cuda.is_available():
        print("[warn] torch cuda not available, falling back to cpu")
        args.torch_device = "cpu"

    # Keep torch and jittor registry access explicit to avoid VD_BACKEND import-time switch.
    from easydict import EasyDict as edict
    from lib.cfg_helper import model_cfg_bank
    from lib.model_zoo.common.get_model import get_model as get_torch_model
    from lib.model_zoo.common.jt_get_model import get_model as get_jt_model

    # Resolve configs.
    cfgm = model_cfg_bank()("vd_four_flow_v1-0")
    text_ctx_cfg = None
    for name, subcfg in cfgm.args.ctx_cfg_list:
        if name == "text":
            text_ctx_cfg = subcfg
    if text_ctx_cfg is None:
        raise RuntimeError("Failed to resolve text ctx cfg from vd_four_flow_v1-0")

    unet_cfg = model_cfg_bank()("openai_unet_2d_v1")

    # Text encoder uses torch internally but returns jt.Var.
    text_ctx_cfg = edict(text_ctx_cfg)
    text_ctx_cfg.args = edict(text_ctx_cfg.get("args", {}))
    text_ctx_cfg.args.local_files_only = True if args.offline else False
    if "torch_device" not in text_ctx_cfg.args:
        # Use torch-device choice for CLIP as well.
        text_ctx_cfg.args.torch_device = args.torch_device
    if args.fp16:
        text_ctx_cfg.args.fp16 = True

    print(
        f"[eps-parity] torch_device={args.torch_device} jt_cuda={bool(args.jt_cuda)} fp16={bool(args.fp16)} "
        f"prompt={args.prompt!r} seed={int(args.seed)} batch={int(args.batch)} size={int(args.size)}"
    )

    print("[eps-parity] building text encoder...")
    text_enc = get_jt_model()(text_ctx_cfg)

    # Instantiate both UNets from the same config.
    torch_unet_cfg = edict(unet_cfg)
    torch_unet_cfg.args = edict(torch_unet_cfg.get("args", {}))
    jt_unet_cfg = edict(unet_cfg)
    jt_unet_cfg.args = edict(jt_unet_cfg.get("args", {}))

    print("[eps-parity] building UNets (torch + jittor)...")
    torch_unet = get_torch_model()(torch_unet_cfg)
    torch_unet.eval()

    jt_unet = get_jt_model()(jt_unet_cfg)
    jt_unet.eval()

    # Load weights.
    if args.vd_ckpt is None:
        args.vd_ckpt = "pretrained/vd-four-flow-v1-0-fp16.pth" if args.fp16 else "pretrained/vd-four-flow-v1-0.pth"

    print(f"[eps-parity] loading weights from: {args.vd_ckpt}")
    sd = _load_unet_state_dict_from_vd_pth(args.vd_ckpt, prefix="diffuser.image.")

    missing_t, unexpected_t = torch_unet.load_state_dict(sd, strict=False)
    if missing_t or unexpected_t:
        print(f"[eps-parity] torch load_state_dict: missing={len(missing_t)} unexpected={len(unexpected_t)}")

    jt_unet.load_state_dict(sd)

    # Dtype setup.
    torch_unet.to(args.torch_device)
    if args.fp16:
        torch_unet = torch_unet.half()

    # Jittor UNet dtype casting: try to keep full module consistent.
    if args.fp16:
        with jt.no_grad():
            for p in jt_unet.parameters():
                if str(p.dtype) != "float16":
                    p.update(p.float16())
    else:
        with jt.no_grad():
            for p in jt_unet.parameters():
                if str(p.dtype) != "float32":
                    p.update(p.float32())

    # Build conditioning.
    print("[eps-parity] encoding text context...")
    c_jt = text_enc.encode([args.prompt])
    u_jt = text_enc.encode([""])

    # Repeat for batch.
    if int(args.batch) > 1:
        c_jt = c_jt.broadcast((int(args.batch),) + tuple(c_jt.shape[1:]), (0,))
        u_jt = u_jt.broadcast((int(args.batch),) + tuple(u_jt.shape[1:]), (0,))

    # Convert jt -> torch for torch UNet.
    c_torch = torch.from_numpy(c_jt.numpy()).to(args.torch_device)
    u_torch = torch.from_numpy(u_jt.numpy()).to(args.torch_device)
    if args.fp16:
        c_torch = c_torch.half()
        u_torch = u_torch.half()

    # Create deterministic x_t.
    h = w = int(args.size) // 8
    shape = (int(args.batch), 4, h, w)
    np.random.seed(int(args.seed))
    x_np = np.random.randn(*shape).astype(np.float16 if args.fp16 else np.float32)

    x_torch = torch.from_numpy(x_np).to(args.torch_device)
    x_jt = jt.array(x_np)
    if jt.flags.use_cuda:
        x_jt = x_jt.cuda()

    # Probe timesteps.
    t_list = _parse_int_list(args.t_list)
    if not t_list:
        raise ValueError("--t-list is empty")

    guidance = float(args.guidance)

    for t in t_list:
        print(f"\n[eps-parity] ===== t={int(t)} =====")

        t_torch = torch.full((shape[0],), int(t), device=args.torch_device, dtype=torch.long)
        t_jt = jt.array(np.full((shape[0],), int(t), dtype=np.int32))
        if jt.flags.use_cuda:
            t_jt = t_jt.cuda()

        with torch.no_grad():
            eps_t_u = torch_unet(x_torch, t_torch, u_torch)
            eps_t_c = torch_unet(x_torch, t_torch, c_torch)
            eps_t_g = eps_t_u + guidance * (eps_t_c - eps_t_u)

        eps_j_u = jt_unet(x_jt, t_jt, u_jt)
        eps_j_c = jt_unet(x_jt, t_jt, c_jt)
        eps_j_g = eps_j_u + guidance * (eps_j_c - eps_j_u)

        # Convert to numpy for comparison.
        eps_t_u_np = eps_t_u.detach().float().cpu().numpy()
        eps_t_c_np = eps_t_c.detach().float().cpu().numpy()
        eps_t_g_np = eps_t_g.detach().float().cpu().numpy()

        eps_j_u_np = eps_j_u.float32().numpy()
        eps_j_c_np = eps_j_c.float32().numpy()
        eps_j_g_np = eps_j_g.float32().numpy()

        _print_stats(_tensor_stats_np(eps_t_u_np, "torch_eps_u"))
        _print_stats(_tensor_stats_np(eps_j_u_np, "jt_eps_u"))
        _print_stats(_tensor_stats_np(eps_t_c_np, "torch_eps_c"))
        _print_stats(_tensor_stats_np(eps_j_c_np, "jt_eps_c"))
        _print_stats(_tensor_stats_np(eps_t_g_np, "torch_eps_g"))
        _print_stats(_tensor_stats_np(eps_j_g_np, "jt_eps_g"))

        # Error metrics.
        def _rel_l2(a, b, eps=1e-12):
            import numpy as np

            a = np.asarray(a).reshape(-1)
            b = np.asarray(b).reshape(-1)
            num = np.linalg.norm(a - b)
            den = np.linalg.norm(a) + eps
            return float(num / den)

        def _max_abs(a, b):
            import numpy as np

            return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))

        print(
            "[eps-parity] uncond: rel_l2={:.6e} max_abs={:.6e}".format(
                _rel_l2(eps_t_u_np, eps_j_u_np), _max_abs(eps_t_u_np, eps_j_u_np)
            )
        )
        print(
            "[eps-parity] cond  : rel_l2={:.6e} max_abs={:.6e}".format(
                _rel_l2(eps_t_c_np, eps_j_c_np), _max_abs(eps_t_c_np, eps_j_c_np)
            )
        )
        print(
            "[eps-parity] guided: rel_l2={:.6e} max_abs={:.6e}".format(
                _rel_l2(eps_t_g_np, eps_j_g_np), _max_abs(eps_t_g_np, eps_j_g_np)
            )
        )


if __name__ == "__main__":
    main()
