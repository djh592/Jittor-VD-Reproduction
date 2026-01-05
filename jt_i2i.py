#!/usr/bin/env python
import argparse
import os
from typing import List, Tuple

from lib.batch_io import compute_seed, ensure_dir, iter_csv_rows, open_manifest, row_get, sanitize_id, write_jsonl_line


def _load_sd_prefix(pth_path: str, prefix: str) -> dict:
    import torch

    sd_full = torch.load(pth_path, map_location="cpu")
    sd = {}
    for k, v in sd_full.items():
        if k.startswith(prefix):
            sd[k[len(prefix) :]] = v
    return sd


def _split_out_paths(out: str, n: int) -> List[str]:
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


def _build_image_vae(vae_pth: str, torch_device: str):
    from lib.cfg_helper import model_cfg_bank
    from lib.model_zoo.common.get_model import get_model as get_torch_model

    cfg = model_cfg_bank()("autokl_v1")
    cfg.pth = vae_pth
    cfg.strict_sd = False

    vae = get_torch_model()(cfg, verbose=False)
    vae.eval().to(torch_device)
    return vae


def _vae_encode_latents(pil_img, vae, torch_device: str, latent_scale: float):
    import torch
    import torchvision.transforms as tvtrans

    img = pil_img.convert("RGB")
    x = tvtrans.ToTensor()(img).unsqueeze(0).to(torch_device)

    with torch.no_grad():
        z = vae.encode(x)
        if isinstance(z, (tuple, list)):
            z = z[0]

    return z * float(latent_scale)


def _vae_decode_latents(latents_jt, vae, torch_device: str, latent_scale: float):
    import torch

    z = torch.from_numpy(latents_jt.numpy()).to(torch_device).float()
    z = z / float(latent_scale)

    with torch.no_grad():
        x = vae.decode(z)
        # AutoencoderKL.decode() in this repo returns values in [0, 1].
        x = x.clamp(0, 1)

    return x


def _to_pil_list(x_torch):
    import torchvision.transforms as tvtrans

    return [tvtrans.ToPILImage()(x_torch[i].detach().cpu()) for i in range(x_torch.shape[0])]


def _adjust_rank_like_app(x, lvl: float, max_drop_rank=(1, 5), q: int = 20):
    """Port of app.py adjust_rank (torch ops). x is torch.Tensor [B, T, D]."""
    import numpy as np
    import torch

    if lvl == 0.5:
        return x

    fp16 = x.dtype == torch.float16
    if fp16:
        x = x.float()

    def decompose(xx, q=20, niter=100):
        x_mean = xx.mean(-1, keepdim=True)
        x_input = xx - x_mean
        u, s, v = torch.pca_lowrank(x_input, q=q, center=False, niter=niter)
        ss = torch.stack([torch.diag(si) for si in s])
        x_lowrank = torch.bmm(torch.bmm(u, ss), torch.permute(v, [0, 2, 1]))
        x_remain = x_input - x_lowrank
        return u, s, v, x_mean, x_remain

    max_semantic_drop_rank = int(max_drop_rank[0])
    max_style_drop_rank = int(max_drop_rank[1])

    def t2y0_semf_wrapper(t0, y00, t1, y01):
        return lambda t: (np.exp((t - 0.5) * 2) - t0) / (t1 - t0) * (y01 - y00) + y00

    t0, y00 = np.exp((0 - 0.5) * 2), -max_semantic_drop_rank
    t1, y01 = np.exp((0.5 - 0.5) * 2), 1
    t2y0_semf = t2y0_semf_wrapper(t0, y00, t1, y01)

    def x2y_semf_wrapper(x0, x1, y1):
        return lambda xx, y0: (xx - x0) / (x1 - x0) * (y1 - y0) + y0

    x0 = 0
    x1, y1 = max_semantic_drop_rank + 1, 1
    x2y_semf = x2y_semf_wrapper(x0, x1, y1)

    def t2y0_styf_wrapper(t0, y00, t1, y01):
        return lambda t: (np.exp((t - 0.5) * 2) - t0) / (t1 - t0) * (y01 - y00) + y00

    t0, y00 = np.exp((1 - 0.5) * 2), -(q - max_style_drop_rank)
    t1, y01 = np.exp((0.5 - 0.5) * 2), 1
    t2y0_styf = t2y0_styf_wrapper(t0, y00, t1, y01)

    def x2y_styf_wrapper(x0, x1, y1):
        return lambda xx, y0: (xx - x0) / (x1 - x0) * (y1 - y0) + y0

    x0 = q - 1
    x1, y1 = max_style_drop_rank - 1, 1
    x2y_styf = x2y_styf_wrapper(x0, x1, y1)

    std_save = x.std(axis=[-2, -1])

    u, s, v, x_mean, x_remain = decompose(x, q=q)

    if lvl < 0.5:
        for xi in range(0, max_semantic_drop_rank + 1):
            y0 = t2y0_semf(lvl)
            yi = x2y_semf(xi, y0)
            yi = 0 if yi < 0 else yi
            s[:, xi] *= yi

    elif lvl > 0.5:
        for xi in range(max_style_drop_rank, q):
            y0 = t2y0_styf(lvl)
            yi = x2y_styf(xi, y0)
            yi = 0 if yi < 0 else yi
            s[:, xi] *= yi
        x_remain = 0

    ss = torch.stack([torch.diag(si) for si in s])
    x_lowrank = torch.bmm(torch.bmm(u, ss), torch.permute(v, [0, 2, 1]))
    x_new = x_lowrank + x_mean + x_remain

    std_new = x_new.std(axis=[-2, -1])
    x_new = x_new / std_new * std_save

    if fp16:
        x_new = x_new.half()

    return x_new


def _simple_color_adjust(cx_torch, x_out_torch):
    """Match app.py 'Simple' color adjustment."""
    import torch

    # cx_torch: [1, 3, H, W] in [0,1]
    cx_mean = cx_torch.view(1, 3, -1).mean(-1)[:, :, None, None]
    cx_std = cx_torch.view(1, 3, -1).std(-1)[:, :, None, None]

    imout_mean = x_out_torch.view(x_out_torch.shape[0], 3, -1).mean(-1)[:, :, None, None]
    imout_std = x_out_torch.view(x_out_torch.shape[0], 3, -1).std(-1)[:, :, None, None]

    x_adj = (x_out_torch - imout_mean) / imout_std * cx_std + cx_mean
    x_adj = torch.clamp(x_adj, 0, 1)
    return x_adj


def main():
    parser = argparse.ArgumentParser(
        description="Versatile Diffusion v1.0 Image-Variation (mixed backend: Jittor UNet+DDIM, torch CLIP-image + torch VAE encode/decode)"
    )
    # Defaults align with app.py (vd_inference)
    parser.add_argument("--image", required=False, help="Path to input image")
    parser.add_argument("--size", type=int, default=512, help="Square image size (divisible by 8)")
    parser.add_argument("--steps", type=int, default=50, help="DDIM steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="CFG scale")
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=2)
    parser.add_argument(
        "--sample-batch",
        type=int,
        default=None,
        help="Micro-batch size for sampling to reduce GPU memory (default: use --n-samples)",
    )

    parser.add_argument("--fid-lvl", type=float, default=0.0, help="Fidelity in [0,1]; 1 = return input, 0 = free variation")
    parser.add_argument("--fcs-lvl", type=float, default=0.5, help="Focus in [0,1]; 0 = semantic, 1 = style")
    parser.add_argument("--clr-adj", default="Simple", choices=["None", "Simple"], help="Color adjustment")

    parser.add_argument("--vd-ckpt", default="pretrained/vd-four-flow-v1-0.pth")
    parser.add_argument("--vae-pth", default="pretrained/kl-f8.pth")
    parser.add_argument("--out", default="outputs/jt_app_examples/i2i/jt_i2i.png")

    # CSV batch mode
    parser.add_argument("--csv", help="CSV with columns like idx,img_path (prompt ignored for i2i)")
    parser.add_argument("--out-dir", default=None, help="Batch output dir (default: dirname(--out))")
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=20)
    parser.add_argument("--csv-idx-col", default="idx")
    parser.add_argument("--csv-img-col", default="img_path")
    parser.add_argument("--append-manifest", action="store_true")

    parser.add_argument("--use-cuda", action="store_true", help="Enable Jittor CUDA")
    parser.add_argument("--torch-device", default=None, choices=["cpu", "cuda"], help="Device for torch CLIP/VAE")

    args = parser.parse_args()

    if not args.csv and not args.image:
        raise SystemExit("--image is required when --csv is not provided")

    os.environ["VD_BACKEND"] = "jittor"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import numpy as np
    import jittor as jt
    import PIL.Image
    import torch
    import torchvision.transforms as tvtrans

    jt.flags.lazy_execution = 0
    if args.use_cuda:
        jt.flags.use_cuda = 1

    torch_device = args.torch_device
    if torch_device is None:
        torch_device = "cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu"

    from easydict import EasyDict as edict
    from lib.cfg_helper import model_cfg_bank
    from lib.model_zoo import get_model
    from lib.model_zoo.jt_ddim import DDIMSampler

    cfgm = model_cfg_bank()("vd_four_flow_v1-0")
    beta_linear_start = float(cfgm.args.get("beta_linear_start", 0.00085))
    beta_linear_end = float(cfgm.args.get("beta_linear_end", 0.012))
    timesteps = int(cfgm.args.get("timesteps", 1000))
    latent_scale = float(cfgm.args.get("latent_scale_factor", {}).get("image", 0.18215))

    image_ctx_cfg = None
    unet_cfg = None
    for name, subcfg in cfgm.args.ctx_cfg_list:
        if name == "image":
            image_ctx_cfg = subcfg
    for name, subcfg in cfgm.args.diffuser_cfg_list:
        if name == "image":
            unet_cfg = subcfg
    if image_ctx_cfg is None or unet_cfg is None:
        raise RuntimeError("Failed to resolve image ctx / image diffuser cfg from vd_four_flow_v1-0")

    image_ctx_cfg = edict(image_ctx_cfg)
    image_ctx_cfg.args = edict(image_ctx_cfg.get("args", {}))
    image_ctx_cfg.args.local_files_only = True
    image_ctx_cfg.args.torch_device = torch_device
    img_ctx_enc = get_model()(image_ctx_cfg)

    unet_cfg = edict(unet_cfg)
    unet_cfg.args = edict(unet_cfg.get("args", {}))
    unet = get_model()(unet_cfg)
    unet.eval()

    unet_sd = _load_sd_prefix(args.vd_ckpt, prefix="diffuser.image.")
    unet.load_state_dict(unet_sd)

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
            return self.unet(x_info["x"], t, c_info["c"])

    sampler = DDIMSampler(DiffusionWrapper(unet))

    h, w = _resolve_hw(args.size)
    BICUBIC = PIL.Image.Resampling.BICUBIC

    n = int(args.n_samples)

    fid_lvl = float(args.fid_lvl)
    if fid_lvl < 0:
        fid_lvl = 0.0
    if fid_lvl > 1:
        fid_lvl = 1.0

    # Build torch VAE once.
    vae = _build_image_vae(args.vae_pth, torch_device=torch_device)

    def _set_seed(seed: int):
        np.random.seed(int(seed))
        jt.set_global_seed(int(seed) + 100)
        torch.manual_seed(int(seed) + 100)

    def _run_one(image_path: str, *, seed: int) -> List[Tuple[str, "PIL.Image.Image"]]:
        im = PIL.Image.open(image_path).convert("RGB").resize((w, h), resample=BICUBIC)

        # Special-case: fid=1 returns the input.
        if fid_lvl == 1.0:
            return [("input", im) for _ in range(n)]

        # Prepare cx for color adjustment and for the torch VAE encoder.
        cx = tvtrans.ToTensor()(im).unsqueeze(0).to(torch_device)

        # Conditioning: CLIP image ctx.
        c_np = img_ctx_enc.encode([im]).numpy()

        # Focus / disentanglement behavior matches app.py (v1.0 sets disentanglement_noglobal=True).
        fcs_lvl = float(args.fcs_lvl)
        if fcs_lvl < 0:
            fcs_lvl = 0.0
        if fcs_lvl > 1:
            fcs_lvl = 1.0

        # Apply focus control in torch, then convert back to jt.
        c_t = torch.from_numpy(c_np).to(torch_device)
        c_glb = c_t[:, 0:1]
        c_loc = c_t[:, 1:]
        c_loc = _adjust_rank_like_app(c_loc, fcs_lvl, max_drop_rank=(1, 5), q=20)
        c_t = torch.cat([c_glb, c_loc], dim=1)

        c_base = jt.array(c_t.detach().cpu().numpy())
        u_base = jt.zeros_like(c_base)

        if args.use_cuda and jt.flags.use_cuda:
            c_base = c_base.cuda()
            u_base = u_base.cuda()

        # VAE encode x0 if fid != 0; else start from noise.
        x0_jt_base = None
        x0_forward_timesteps = None
        if fid_lvl != 0.0:
            x0 = _vae_encode_latents(im, vae, torch_device=torch_device, latent_scale=latent_scale)
            step = int(int(args.steps) * (1.0 - fid_lvl))
            x0_jt_base = jt.array(x0.detach().cpu().numpy())
            if args.use_cuda and jt.flags.use_cuda:
                x0_jt_base = x0_jt_base.cuda()
            x0_forward_timesteps = step

        # Micro-batch sampling to avoid CUDA OOM.
        total_n = int(n)
        sb = int(args.sample_batch) if args.sample_batch else total_n
        sb = max(1, min(sb, total_n))

        all_ims: List["PIL.Image.Image"] = []
        for start in range(0, total_n, sb):
            bs = min(sb, total_n - start)

            # Deterministic per-sample seeds, independent of sb.
            _set_seed(int(seed) + int(start))

            c = c_base.repeat(bs, 1, 1)
            u = u_base.repeat(bs, 1, 1)

            x_info = {"type": "image"}
            shape = [bs, 4, h // 8, w // 8]
            if x0_jt_base is not None:
                x0_jt = x0_jt_base.repeat(bs, 1, 1, 1)
                x_info = {
                    "type": "image",
                    "x0": x0_jt,
                    "x0_forward_timesteps": int(x0_forward_timesteps),
                }
                shape = list(x0_jt.shape)

            x_jt, _ = sampler.sample(
                steps=int(args.steps),
                shape=shape,
                x_info=x_info,
                c_info={
                    "type": "image",
                    "conditioning": c,
                    "unconditional_conditioning": u,
                    "unconditional_guidance_scale": float(args.guidance),
                },
                eta=float(args.eta),
                verbose=False,
            )

            x_out = _vae_decode_latents(x_jt, vae, torch_device=torch_device, latent_scale=latent_scale)
            if args.clr_adj == "Simple":
                x_out = _simple_color_adjust(cx, x_out)

            all_ims.extend(_to_pil_list(x_out))

        return [("sample", im_out) for im_out in all_ims]

    if args.csv:
        out_dir = args.out_dir or (os.path.dirname(args.out) or ".")
        images_dir = os.path.join(out_dir, "images")
        ensure_dir(images_dir)
        manifest_fp = open_manifest(out_dir, append=bool(args.append_manifest))
        try:
            for row_num, row in iter_csv_rows(args.csv, start_row=int(args.start_row), max_rows=args.max_rows):
                idx_val = row_get(row, args.csv_idx_col, default=str(row_num))
                idx_safe = sanitize_id(idx_val)
                img_path = row_get(row, args.csv_img_col, default=args.image)
                if img_path is None:
                    raise RuntimeError(f"Missing image path in CSV row {row_num} (expected column '{args.csv_img_col}')")

                seed = compute_seed(row=row, base_seed=int(args.base_seed), idx_value=idx_val, row_num=row_num)
                ims = _run_one(img_path, seed=seed)

                out_paths = []
                for i, (_, im_out) in enumerate(ims):
                    p = os.path.join(images_dir, f"{idx_safe}_{i}.png")
                    im_out.save(p)
                    out_paths.append(os.path.relpath(p, out_dir))

                write_jsonl_line(
                    manifest_fp,
                    {
                        "mode": "i2i",
                        "row_num": row_num,
                        "idx": idx_val,
                        "img_path": img_path,
                        "seed": seed,
                        "outputs": out_paths,
                        "params": {
                            "steps": int(args.steps),
                            "eta": float(args.eta),
                            "guidance": float(args.guidance),
                            "n_samples": n,
                            "size": int(args.size),
                            "fid_lvl": float(fid_lvl),
                            "fcs_lvl": float(args.fcs_lvl),
                            "clr_adj": str(args.clr_adj),
                        },
                    },
                )
        finally:
            manifest_fp.close()
        print("Saved batch outputs to:", out_dir)
        return

    ims = _run_one(args.image, seed=int(args.seed))
    out_paths = _split_out_paths(args.out, n)
    for (kind, im_out), p in zip(ims, out_paths):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        im_out.save(p)
        print("Saved:", p)


if __name__ == "__main__":
    main()
