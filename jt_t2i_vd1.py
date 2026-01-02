#!/usr/bin/env python
import argparse
import os
from typing import Optional, Tuple


def _truthy(v: Optional[str]) -> bool:
    if v is None:
        return False
    return v in ("1", "true", "True", "yes", "YES")


def _pick_default_vd_ckpt(use_cuda: bool) -> str:
    # Default to fp32 for stability. fp16 can be enabled explicitly via --fp16.
    return "pretrained/vd-four-flow-v1-0.pth"


def _cast_module_fp32(jt, net) -> None:
    with jt.no_grad():
        for p in net.parameters():
            if str(p.dtype) != "float32":
                p.update(p.float32())


def _cast_module_fp16(jt, net) -> None:
    with jt.no_grad():
        for p in net.parameters():
            if str(p.dtype) != "float16":
                p.update(p.float16())


def _load_unet_state_dict_from_vd_pth(pth_path: str, prefix: str = "diffuser.image."):
    import torch

    sd_full = torch.load(pth_path, map_location="cpu")
    sd = {}
    for k, v in sd_full.items():
        if k.startswith(prefix):
            sd[k[len(prefix) :]] = v
    return sd


def _overlay_text_context_blocks(unet_sd: dict, pth_path: str) -> dict:
    """Overlay diffuser.text context blocks onto an image UNet state dict.

    VD's core design swaps *context* layers based on context type.
    For text-to-image, the original torch `vd.py.apply_model()` uses:
      - global layers from diffuser.image (global_layer_ptr=image)
      - data layers from diffuser.image (x_type=image)
      - context layers from diffuser.text (c_type=text)

    Our standalone Jittor UNet contains global+data+context in one module.
    To match app.py behavior, we replace `context_blocks.*` weights with
    `diffuser.text.context_blocks.*` from the checkpoint.
    """
    import torch

    sd_full = torch.load(pth_path, map_location="cpu")
    out = dict(unet_sd)
    for k, v in sd_full.items():
        if not k.startswith("diffuser.text."):
            continue
        kk = k[len("diffuser.text.") :]
        if kk.startswith("context_blocks."):
            out[kk] = v
    return out


def _decode_latents_with_torch_vae(latents_jt, vae_pth: str, scale_factor: float, torch_device: str):
    import torch
    import torchvision.transforms as tvtrans

    from lib.cfg_helper import model_cfg_bank
    from lib.model_zoo.common.get_model import get_model as get_torch_model

    cfg = model_cfg_bank()("autokl_v1")
    cfg.pth = vae_pth
    cfg.strict_sd = False
    vae = get_torch_model()(cfg, verbose=False)
    vae.eval().to(torch_device)

    dump_stats = os.environ.get("JT_DUMP_LATENT_STATS", "0") in ("1", "true", "True")

    def _tensor_stats(tag: str, t: torch.Tensor, max_items: int = 4):
        if not dump_stats:
            return
        with torch.no_grad():
            b = int(t.shape[0])
            n = min(b, max_items)
            for i in range(n):
                ti = t[i]
                print(
                    f"{tag}[{i}] mean={ti.mean().item():.6f} std={ti.std().item():.6f} "
                    f"min={ti.min().item():.6f} max={ti.max().item():.6f}"
                )

    def _image_tensor_stats(tag: str, t: torch.Tensor, max_items: int = 4):
        if not dump_stats:
            return
        with torch.no_grad():
            b = int(t.shape[0])
            n = min(b, max_items)
            for i in range(n):
                ti = t[i]
                sat_hi = (ti > 0.98).float().mean().item()
                sat_lo = (ti < 0.02).float().mean().item()
                ch_mean = ti.mean(dim=(1, 2)).detach().cpu().numpy()
                ch_std = ti.std(dim=(1, 2)).detach().cpu().numpy()
                print(
                    f"{tag}[{i}] mean={ti.mean().item():.6f} std={ti.std().item():.6f} "
                    f"min={ti.min().item():.6f} max={ti.max().item():.6f} sat_hi={sat_hi:.6f} sat_lo={sat_lo:.6f} "
                    f"ch_mean={ch_mean} ch_std={ch_std}"
                )

    z = torch.from_numpy(latents_jt.numpy()).to(torch_device)
    z = z.float()
    _tensor_stats("[latent] jt->torch (pre /scale)", z)

    z = z / float(scale_factor)
    _tensor_stats(f"[latent] torch (post /scale={float(scale_factor)})", z)

    with torch.no_grad():
        x = vae.decode(z)
        # AutoencoderKL.decode() in this repo already returns values in [0, 1]
        # (it does torch.clamp((dec+1)/2, 0, 1)). Keep a defensive clamp only.
        x = x.clamp(0, 1)

    _image_tensor_stats("[image] torch (post decode)", x)

    return [tvtrans.ToPILImage()(x[i].detach().cpu()) for i in range(x.shape[0])]


def _split_out_paths(out: str, n: int):
    if n <= 1:
        return [out]

    root, ext = os.path.splitext(out)
    if ext == "":
        ext = ".png"
    return [f"{root}_{i}{ext}" for i in range(n)]


def _resolve_hw(size: int) -> Tuple[int, int]:
    h = int(size)
    w = int(size)
    if h % 8 != 0 or w % 8 != 0:
        raise ValueError("--size must be divisible by 8 (latent downsample is 8x)")
    return h, w


def main():
    # Defaults align with app.py (vd_inference):
    # - output_dim: 512
    # - ddim_steps: 50
    # - eta: 0.0
    # - CFG scale (text-to-image): 7.5
    # - n_sample_image: 2
    parser = argparse.ArgumentParser(
        description="VD v1.0-aligned Text-to-Image (mixed backend: Jittor UNet+DDIM, torch CLIP+VAE)"
    )
    parser.add_argument("--prompt", default="a photo of a corgi wearing sunglasses")
    parser.add_argument("--size", type=int, default=512, help="Image size (square, divisible by 8)")
    parser.add_argument("--steps", type=int, default=50, help="DDIM steps (default matches app.py)")
    parser.add_argument("--guidance", type=float, default=7.5, help="CFG scale (default matches app.py)")
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n-samples", type=int, default=2, help="Number of samples (default matches app.py)")
    parser.add_argument("--out", default="jt_t2i_vd1.png", help="Output path (suffix _0/_1 added if n>1)")

    parser.add_argument("--vd-ckpt", default=None, help="VD checkpoint path (.pth); defaults to pretrained/vd-four-flow-v1-0(.pth)")
    parser.add_argument("--vae-pth", default="pretrained/kl-f8.pth")

    parser.add_argument("--use-cuda", action="store_true", help="Enable Jittor CUDA")
    parser.add_argument("--fp16", action="store_true", help="(Experimental) Use fp16 checkpoint + fp16 conditioning")
    parser.add_argument("--lazy", action="store_true", help="Enable Jittor lazy execution (may look like stalls)")

    parser.add_argument("--offline", action="store_true", default=True, help="Force HuggingFace offline mode")
    parser.add_argument("--online", action="store_true", help="Allow HuggingFace network access")
    parser.add_argument("--torch-device", default=None, choices=["cpu", "cuda"], help="Device for torch CLIP/VAE")
    parser.add_argument(
        "--no-swap-text-context",
        action="store_true",
        help="Disable loading diffuser.text context_blocks into the image UNet (debug only).",
    )

    parser.add_argument("--ddim-debug", action="store_true", help="Print per-step DDIM timing")
    parser.add_argument("--ddim-sync", action="store_true", help="Force sync each DDIM step")

    args = parser.parse_args()

    if args.online:
        args.offline = False

    os.environ["VD_BACKEND"] = "jittor"

    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if args.ddim_debug:
        os.environ["JT_DDIM_DEBUG"] = "1"
    if args.ddim_sync:
        os.environ["JT_DDIM_SYNC"] = "1"

    import numpy as np
    import jittor as jt

    if not args.lazy and hasattr(jt.flags, "lazy_execution"):
        jt.flags.lazy_execution = 0

    if args.use_cuda:
        jt.flags.use_cuda = 1

    from easydict import EasyDict as edict
    from lib.cfg_helper import model_cfg_bank
    from lib.model_zoo import get_model
    from lib.model_zoo.jt_ddim import DDIMSampler

    cfgm = model_cfg_bank()("vd_four_flow_v1-0")
    beta_linear_start = float(cfgm.args.get("beta_linear_start", 0.00085))
    beta_linear_end = float(cfgm.args.get("beta_linear_end", 0.012))
    timesteps = int(cfgm.args.get("timesteps", 1000))
    latent_scale = float(cfgm.args.get("latent_scale_factor", {}).get("image", 0.18215))

    # Extract model component configs from the same model cfg.
    text_ctx_cfg = None
    unet_cfg = None
    for name, subcfg in cfgm.args.ctx_cfg_list:
        if name == "text":
            text_ctx_cfg = subcfg
    for name, subcfg in cfgm.args.diffuser_cfg_list:
        if name == "image":
            unet_cfg = subcfg

    if text_ctx_cfg is None or unet_cfg is None:
        raise RuntimeError("Failed to resolve text ctx / image diffuser cfg from vd_four_flow_v1-0")

    # Ensure we can force offline behavior even if cfg has empty args.
    text_ctx_cfg = edict(text_ctx_cfg)
    text_ctx_cfg.args = edict(text_ctx_cfg.get("args", {}))
    if "local_files_only" not in text_ctx_cfg.args:
        text_ctx_cfg.args.local_files_only = True if args.offline else False
    if "torch_device" not in text_ctx_cfg.args and args.torch_device is not None:
        text_ctx_cfg.args.torch_device = args.torch_device
    # Align with app.py fp16 path, but make it explicit to avoid mixed-dtype failures.
    if args.fp16 and ("fp16" not in text_ctx_cfg.args):
        text_ctx_cfg.args.fp16 = True

    text_enc = get_model()(text_ctx_cfg)

    unet_cfg = edict(unet_cfg)
    unet_cfg.args = edict(unet_cfg.get("args", {}))
    unet = get_model()(unet_cfg)
    unet.eval()

    if args.vd_ckpt is not None:
        vd_ckpt = args.vd_ckpt
    else:
        if args.fp16:
            cand = "pretrained/vd-four-flow-v1-0-fp16.pth"
            vd_ckpt = cand if os.path.exists(cand) else "pretrained/vd-four-flow-v1-0.pth"
        else:
            vd_ckpt = _pick_default_vd_ckpt(use_cuda=args.use_cuda)
    unet_sd = _load_unet_state_dict_from_vd_pth(vd_ckpt, prefix="diffuser.image.")
    if not args.no_swap_text_context:
        unet_sd = _overlay_text_context_blocks(unet_sd, vd_ckpt)
    unet.load_state_dict(unet_sd)

    force_fp32 = (not args.use_cuda) or _truthy(os.environ.get("JT_FORCE_FP32")) or (not args.fp16)
    if force_fp32:
        _cast_module_fp32(jt, unet)
    else:
        # Align with app.py fp16 path: make the whole UNet fp16 to avoid mixed-dtype matmul.
        if "fp16" in os.path.basename(vd_ckpt):
            _cast_module_fp16(jt, unet)

    class DiffusionWrapper(jt.nn.Module):
        def __init__(self, unet):
            super().__init__()
            self.unet = unet

            from lib.model_zoo.jt_diffusion_utils import make_beta_schedule

            betas = make_beta_schedule(
                "linear",
                timesteps,
                linear_start=beta_linear_start,
                linear_end=beta_linear_end,
            )
            alphas = 1.0 - betas
            alphas_cumprod = np.cumprod(alphas, axis=0)
            alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

            self.num_timesteps = int(timesteps)
            self.betas = jt.array(betas, dtype=jt.float32).stop_grad()
            self.alphas_cumprod = jt.array(alphas_cumprod, dtype=jt.float32).stop_grad()
            self.alphas_cumprod_prev = jt.array(alphas_cumprod_prev, dtype=jt.float32).stop_grad()
            self.sqrt_alphas_cumprod = jt.sqrt(self.alphas_cumprod)
            self.sqrt_one_minus_alphas_cumprod = jt.sqrt(1.0 - self.alphas_cumprod)

        def q_sample(self, x_start, t, noise=None):
            from lib.model_zoo.jt_diffusion_utils import extract_into_tensor

            if noise is None:
                noise = jt.randn(x_start.shape).cast(x_start.dtype)
            return (
                extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
                + extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
            )

        def apply_model(self, x_info, t, c_info):
            x = x_info["x"]
            c = c_info["c"]
            return self.unet(x, t, c)

    sampler = DDIMSampler(DiffusionWrapper(unet))

    # Conditioning (match app.py behavior)
    n = int(args.n_samples)
    u = text_enc.encode([""]).repeat(n, 1, 1)
    c = text_enc.encode([args.prompt]).repeat(n, 1, 1)

    h, w = _resolve_hw(args.size)
    shape = [n, 4, h // 8, w // 8]

    np.random.seed(args.seed)
    jt.set_global_seed(args.seed + 100)
    try:
        import torch
        torch.manual_seed(args.seed + 100)
    except Exception:
        pass

    x, _ = sampler.sample(
        steps=int(args.steps),
        shape=shape,
        x_info={"type": "image"},
        c_info={
            "type": "text",
            "conditioning": c,
            "unconditional_conditioning": u,
            "unconditional_guidance_scale": float(args.guidance),
        },
        eta=float(args.eta),
        verbose=False,
    )

    if os.environ.get("JT_DUMP_LATENT_STATS", "0") in ("1", "true", "True"):
        # x is jt.Var (latent in scaled space, i.e. multiplied by latent_scale in training convention)
        x_np = x.numpy()
        b = int(x_np.shape[0])
        for i in range(min(b, 4)):
            xi = x_np[i]
            print(
                f"[latent] jt (sampler output)[{i}] "
                f"mean={float(xi.mean()):.6f} std={float(xi.std()):.6f} min={float(xi.min()):.6f} max={float(xi.max()):.6f}"
            )

    torch_device = args.torch_device
    if torch_device is None:
        try:
            import torch

            torch_device = "cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu"
        except Exception:
            torch_device = "cpu"

    ims = _decode_latents_with_torch_vae(x, vae_pth=args.vae_pth, scale_factor=latent_scale, torch_device=torch_device)

    out_paths = _split_out_paths(args.out, n)
    for im, p in zip(ims, out_paths):
        im.save(p)
        print("Saved:", p)


if __name__ == "__main__":
    main()
