#!/usr/bin/env python
import argparse
import os
from typing import List, Optional, Tuple

from lib.batch_io import compute_seed, ensure_dir, iter_csv_rows, open_manifest, row_get, sanitize_id, write_jsonl_line


def remove_duplicate_word(text: str) -> str:
    words = text.split()
    if not words:
        return ""
    dedup = [words[0]]
    for w in words[1:]:
        if w != dedup[-1]:
            dedup.append(w)
    return " ".join(dedup)


def _split_out_paths(out: str, n: int) -> List[str]:
    if n <= 1:
        return [out]
    root, ext = os.path.splitext(out)
    if ext == "":
        ext = ".txt"
    return [f"{root}_{i}{ext}" for i in range(n)]


def _resolve_hw(size: int) -> Tuple[int, int]:
    h = int(size)
    w = int(size)
    if h % 8 != 0 or w % 8 != 0:
        raise ValueError("--size must be divisible by 8")
    return h, w


def _collect_image_paths(image: Optional[str], image_dir: Optional[str]) -> List[str]:
    paths: List[str] = []
    if image_dir:
        for fname in sorted(os.listdir(image_dir)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                paths.append(os.path.join(image_dir, fname))
    if image:
        paths.append(image)
    # dedup while preserving order
    seen = set()
    uniq = []
    for p in paths:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


def _load_sd_prefix(pth_path: str, prefix: str) -> dict:
    import torch

    sd_full = torch.load(pth_path, map_location="cpu")
    sd = {}
    for k, v in sd_full.items():
        if k.startswith(prefix):
            sd[k[len(prefix) :]] = v
    return sd


def _overlay_image_global_and_context_for_i2t(unet_text_sd: dict, pth_path: str) -> dict:
    """Match app.py I2T routing: global/context from diffuser.image, data from diffuser.text."""
    import torch

    sd_full = torch.load(pth_path, map_location="cpu")
    out = dict(unet_text_sd)

    for k, v in sd_full.items():
        if k.startswith("diffuser.image.time_embed."):
            out[k[len("diffuser.image.") :]] = v
        elif k.startswith("diffuser.image.context_blocks."):
            out[k[len("diffuser.image.") :]] = v

    return out


def _build_text_vae(text_vae_pth: str, torch_device: str):
    from lib.cfg_helper import model_cfg_bank
    from lib.model_zoo.common.get_model import get_model as get_torch_model

    cfg = model_cfg_bank()("optimus_v1")
    cfg.strict_sd = False
    cfg.pth = text_vae_pth

    vae = get_torch_model()(cfg, verbose=False)
    vae.eval().to(torch_device)
    return vae


def _decode_text_latents(text_vae, latents_jt, temperature: float, torch_device: str) -> List[str]:
    import torch

    z = torch.from_numpy(latents_jt.numpy()).to(torch_device).float()
    with torch.no_grad():
        tx = text_vae.decode(z, temperature=float(temperature))
    return [remove_duplicate_word(t) for t in tx]


def main():
    parser = argparse.ArgumentParser(
        description="Versatile Diffusion v1.0 Image-to-Text (Jittor text diffuser + DDIM, torch CLIP image ctx + Optimus decode)"
    )
    parser.add_argument("--image", required=False, help="Input image path")
    parser.add_argument("--image-dir", help="Process all jpg/jpeg/png in a directory")
    parser.add_argument("--size", type=int, default=512, help="Resize input image to size x size")
    parser.add_argument("--steps", type=int, default=50, help="DDIM steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="CFG scale for image condition")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM eta")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n-samples", type=int, default=4, help="Number of text samples")
    parser.add_argument("--temperature", type=float, default=1.0, help="Optimus decode temperature")

    parser.add_argument("--vd-ckpt", default="pretrained/vd-four-flow-v1-0.pth")
    parser.add_argument("--text-vae-pth", default="pretrained/optimus-vae.pth")

    parser.add_argument("--out", default="outputs/jt_app_examples/i2t/jt_i2t.txt")
    parser.add_argument("--use-cuda", action="store_true", help="Enable Jittor CUDA")
    parser.add_argument("--torch-device", default=None, choices=["cpu", "cuda"], help="Torch device for CLIP/Optimus")

    # CSV batch mode
    parser.add_argument("--csv", help="CSV with columns like idx,img_path (prompt ignored for i2t)")
    parser.add_argument("--out-dir", default=None, help="Batch output dir (default: dirname(--out))")
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=123)
    parser.add_argument("--csv-idx-col", default="idx")
    parser.add_argument("--csv-img-col", default="img_path")
    parser.add_argument("--append-manifest", action="store_true")

    args = parser.parse_args()

    os.environ["VD_BACKEND"] = "jittor"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import numpy as np
    import jittor as jt

    jt.flags.lazy_execution = 0
    if args.use_cuda:
        jt.flags.use_cuda = 1

    import PIL.Image

    h, w = _resolve_hw(args.size)
    BICUBIC = PIL.Image.Resampling.BICUBIC

    image_paths = _collect_image_paths(args.image, args.image_dir)
    if not image_paths and not args.csv:
        raise RuntimeError("No images to process (use --image or --image-dir)")

    im_u = PIL.Image.new("RGB", (w, h), color=(0, 0, 0))

    # Resolve torch device (default CPU to avoid GPU contention).
    torch_device = args.torch_device
    if torch_device is None:
        try:
            import torch

            torch_device = "cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu"
        except Exception:
            torch_device = "cpu"

    from easydict import EasyDict as edict
    from lib.cfg_helper import model_cfg_bank
    from lib.model_zoo import get_model
    from lib.model_zoo.jt_ddim import DDIMSampler

    cfgm = model_cfg_bank()("vd_four_flow_v1-0")
    beta_linear_start = float(cfgm.args.get("beta_linear_start", 0.00085))
    beta_linear_end = float(cfgm.args.get("beta_linear_end", 0.012))
    timesteps = int(cfgm.args.get("timesteps", 1000))

    image_ctx_cfg = None
    text_unet_cfg = None
    for name, subcfg in cfgm.args.ctx_cfg_list:
        if name == "image":
            image_ctx_cfg = subcfg
    for name, subcfg in cfgm.args.diffuser_cfg_list:
        if name == "text":
            text_unet_cfg = subcfg
    if image_ctx_cfg is None or text_unet_cfg is None:
        raise RuntimeError("Failed to resolve image ctx / text diffuser cfg from vd_four_flow_v1-0")

    image_ctx_cfg = edict(image_ctx_cfg)
    image_ctx_cfg.args = edict(image_ctx_cfg.get("args", {}))
    image_ctx_cfg.args.local_files_only = True
    image_ctx_cfg.args.torch_device = torch_device
    img_ctx_enc = get_model()(image_ctx_cfg)

    text_unet_cfg = edict(text_unet_cfg)
    text_unet_cfg.args = edict(text_unet_cfg.get("args", {}))
    # vd.yaml uses `openai_unet_0d_v1_dc` (data+context only), but the 0D UNet forward
    # expects a time embedding (`time_embed`). For I2T we follow app.py routing by
    # overlaying `time_embed` from the image diffuser, so we must instantiate the
    # module with `global` included.
    text_unet_cfg.args.parts = ["global", "data", "context"]
    text_unet = get_model()(text_unet_cfg)
    text_unet.eval()

    # Load text diffuser weights, then overlay global/context from image diffuser to match app.py routing.
    unet_sd = _load_sd_prefix(args.vd_ckpt, prefix="diffuser.text.")
    unet_sd = _overlay_image_global_and_context_for_i2t(unet_sd, args.vd_ckpt)
    text_unet.load_state_dict(unet_sd)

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

    sampler = DDIMSampler(DiffusionWrapper(text_unet))

    n = int(args.n_samples)

    text_vae = _build_text_vae(args.text_vae_pth, torch_device=torch_device)

    def _set_seed(seed: int):
        np.random.seed(int(seed))
        jt.set_global_seed(int(seed) + 100)
        try:
            import torch

            torch.manual_seed(int(seed) + 100)
        except Exception:
            pass

    def _run_one_image(img_path: str, *, seed: int) -> List[str]:
        im = PIL.Image.open(img_path).convert("RGB").resize((w, h), resample=BICUBIC)

        # CLIP image ctx encoder returns jt.Var (B, 257, 768) typically.
        c = img_ctx_enc.encode([im]).repeat(n, 1, 1)
        u = img_ctx_enc.encode([im_u]).repeat(n, 1, 1)

        shape = [n, 768]
        _set_seed(seed)
        x, _ = sampler.sample(
            steps=int(args.steps),
            shape=shape,
            x_info={"type": "text"},
            c_info={
                "type": "image",
                "conditioning": c,
                "unconditional_conditioning": u,
                "unconditional_guidance_scale": float(args.guidance),
            },
            eta=float(args.eta),
            verbose=False,
        )

        return _decode_text_latents(text_vae, x, temperature=float(args.temperature), torch_device=torch_device)

    if args.csv:
        out_dir = args.out_dir or (os.path.dirname(args.out) or ".")
        texts_dir = os.path.join(out_dir, "texts")
        ensure_dir(texts_dir)
        manifest_fp = open_manifest(out_dir, append=bool(args.append_manifest))
        try:
            for row_num, row in iter_csv_rows(args.csv, start_row=int(args.start_row), max_rows=args.max_rows):
                idx_val = row_get(row, args.csv_idx_col, default=str(row_num))
                idx_safe = sanitize_id(idx_val)
                img_path = row_get(row, args.csv_img_col, default=None)
                if img_path is None:
                    raise RuntimeError(f"Missing image path in CSV row {row_num} (expected column '{args.csv_img_col}')")

                seed = compute_seed(row=row, base_seed=int(args.base_seed), idx_value=idx_val, row_num=row_num)
                texts = _run_one_image(img_path, seed=seed)

                out_txt = os.path.join(texts_dir, f"{idx_safe}.txt")
                with open(out_txt, "w", encoding="utf-8") as f:
                    for t in texts:
                        f.write(t.strip() + "\n")

                write_jsonl_line(
                    manifest_fp,
                    {
                        "mode": "i2t",
                        "row_num": row_num,
                        "idx": idx_val,
                        "img_path": img_path,
                        "seed": seed,
                        "outputs": [os.path.relpath(out_txt, out_dir)],
                        "captions": texts,
                        "params": {
                            "steps": int(args.steps),
                            "eta": float(args.eta),
                            "guidance": float(args.guidance),
                            "n_samples": int(args.n_samples),
                            "temperature": float(args.temperature),
                            "size": int(args.size),
                        },
                    },
                )
        finally:
            manifest_fp.close()

        print("Saved batch outputs to:", out_dir)
        return

    results = []
    for idx, img_path in enumerate(image_paths):
        seed_offset = idx * 31
        texts = _run_one_image(img_path, seed=int(args.seed) + seed_offset)
        results.append((img_path, texts))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for img_path, texts in results:
            for t in texts:
                f.write(f"{img_path}\t{t.strip()}\n")

    print("Saved:", args.out)


if __name__ == "__main__":
    main()