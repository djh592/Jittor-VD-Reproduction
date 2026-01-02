#!/usr/bin/env python
import argparse
import os
from typing import List, Tuple

from lib.batch_io import compute_seed, ensure_dir, iter_csv_rows, open_manifest, row_get, sanitize_id, write_jsonl_line


def _load_unet_state_dict_from_vd_pth(pth_path: str, prefix: str = "diffuser.image.") -> dict:
	import torch

	sd_full = torch.load(pth_path, map_location="cpu")
	sd = {}
	for k, v in sd_full.items():
		if k.startswith(prefix):
			sd[k[len(prefix) :]] = v
	return sd


def _overlay_text_context_blocks(unet_sd: dict, pth_path: str) -> dict:
	"""Match app.py T2I routing by using diffuser.text.context_blocks.* for text context."""
	import torch

	sd_full = torch.load(pth_path, map_location="cpu")
	out = dict(unet_sd)
	for k, v in sd_full.items():
		if not k.startswith("diffuser.text.context_blocks."):
			continue
		kk = k[len("diffuser.text.") :]
		out[kk] = v
	return out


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

	z = torch.from_numpy(latents_jt.numpy()).to(torch_device).float()
	z = z / float(scale_factor)

	with torch.no_grad():
		x = vae.decode(z)
		# AutoencoderKL.decode() in this repo returns values in [0, 1].
		x = x.clamp(0, 1)

	return [tvtrans.ToPILImage()(x[i].detach().cpu()) for i in range(x.shape[0])]


def _build_image_vae(vae_pth: str, torch_device: str):
	from lib.cfg_helper import model_cfg_bank
	from lib.model_zoo.common.get_model import get_model as get_torch_model

	cfg = model_cfg_bank()("autokl_v1")
	cfg.pth = vae_pth
	cfg.strict_sd = False
	vae = get_torch_model()(cfg, verbose=False)
	vae.eval().to(torch_device)
	return vae


def _vae_decode_latents(latents_jt, vae, torch_device: str, scale_factor: float):
	import torch
	import torchvision.transforms as tvtrans

	z = torch.from_numpy(latents_jt.numpy()).to(torch_device).float()
	z = z / float(scale_factor)
	with torch.no_grad():
		x = vae.decode(z)
		# AutoencoderKL.decode() in this repo returns values in [0, 1].
		x = x.clamp(0, 1)
	return [tvtrans.ToPILImage()(x[i].detach().cpu()) for i in range(x.shape[0])]


def main():
	parser = argparse.ArgumentParser(
		description="Versatile Diffusion v1.0 Text-to-Image (mixed backend: Jittor UNet+DDIM, torch VAE decode)"
	)
	# Defaults align with app.py (vd_inference)
	parser.add_argument("--prompt", default="a photo of a corgi wearing sunglasses")
	parser.add_argument("--size", type=int, default=512, help="Square image size (divisible by 8)")
	parser.add_argument("--steps", type=int, default=50, help="DDIM steps")
	parser.add_argument("--guidance", type=float, default=7.5, help="CFG scale")
	parser.add_argument("--eta", type=float, default=0.0)
	parser.add_argument("--seed", type=int, default=123)
	parser.add_argument("--n-samples", type=int, default=2)
	parser.add_argument("--out", default="outputs/jt_app_examples/t2i/jt_t2i.png")

	# CSV batch mode
	parser.add_argument("--csv", help="CSV with columns like idx,prompt (img_path ignored for t2i)")
	parser.add_argument("--out-dir", default=None, help="Batch output dir (default: dirname(--out))")
	parser.add_argument("--start-row", type=int, default=0)
	parser.add_argument("--max-rows", type=int, default=None)
	parser.add_argument("--base-seed", type=int, default=123)
	parser.add_argument("--csv-idx-col", default="idx")
	parser.add_argument("--csv-prompt-col", default="prompt")
	parser.add_argument("--append-manifest", action="store_true")

	parser.add_argument("--vd-ckpt", default="pretrained/vd-four-flow-v1-0.pth")
	parser.add_argument("--vae-pth", default="pretrained/kl-f8.pth")

	parser.add_argument("--use-cuda", action="store_true", help="Enable Jittor CUDA")
	parser.add_argument("--torch-device", default=None, choices=["cpu", "cuda"], help="Device for torch VAE")

	args = parser.parse_args()

	os.environ["VD_BACKEND"] = "jittor"
	os.environ.setdefault("HF_HUB_OFFLINE", "1")
	os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

	import numpy as np
	import jittor as jt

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

	text_ctx_cfg = edict(text_ctx_cfg)
	text_ctx_cfg.args = edict(text_ctx_cfg.get("args", {}))
	text_ctx_cfg.args.local_files_only = True
	if args.torch_device is not None:
		text_ctx_cfg.args.torch_device = args.torch_device
	text_enc = get_model()(text_ctx_cfg)

	unet_cfg = edict(unet_cfg)
	unet_cfg.args = edict(unet_cfg.get("args", {}))
	unet = get_model()(unet_cfg)
	unet.eval()

	unet_sd = _load_unet_state_dict_from_vd_pth(args.vd_ckpt, prefix="diffuser.image.")
	unet_sd = _overlay_text_context_blocks(unet_sd, args.vd_ckpt)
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

		def apply_model(self, x_info, t, c_info):
			return self.unet(x_info["x"], t, c_info["c"])

	sampler = DDIMSampler(DiffusionWrapper(unet))

	n = int(args.n_samples)
	h, w = _resolve_hw(args.size)
	shape = [n, 4, h // 8, w // 8]

	np.random.seed(args.seed)
	jt.set_global_seed(args.seed + 100)
	try:
		import torch

		torch.manual_seed(args.seed + 100)
	except Exception:
		pass

	u = text_enc.encode([""]).repeat(n, 1, 1)
	c = text_enc.encode([args.prompt]).repeat(n, 1, 1)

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

	torch_device = args.torch_device
	if torch_device is None:
		try:
			import torch

			torch_device = "cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu"
		except Exception:
			torch_device = "cpu"

	vae = _build_image_vae(args.vae_pth, torch_device=torch_device)

	def _set_seed(seed: int):
		np.random.seed(int(seed))
		jt.set_global_seed(int(seed) + 100)
		try:
			import torch

			torch.manual_seed(int(seed) + 100)
		except Exception:
			pass

	if args.csv:
		out_dir = args.out_dir or (os.path.dirname(args.out) or ".")
		images_dir = os.path.join(out_dir, "images")
		ensure_dir(images_dir)
		manifest_fp = open_manifest(out_dir, append=bool(args.append_manifest))
		try:
			for row_num, row in iter_csv_rows(args.csv, start_row=int(args.start_row), max_rows=args.max_rows):
				idx_val = row_get(row, args.csv_idx_col, default=str(row_num))
				idx_safe = sanitize_id(idx_val)
				prompt = row_get(row, args.csv_prompt_col, default=args.prompt)
				seed = compute_seed(row=row, base_seed=int(args.base_seed), idx_value=idx_val, row_num=row_num)
				_set_seed(seed)

				u = text_enc.encode([""]).repeat(n, 1, 1)
				c = text_enc.encode([prompt]).repeat(n, 1, 1)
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

				ims = _vae_decode_latents(x, vae, torch_device=torch_device, scale_factor=latent_scale)
				out_paths = []
				for i in range(n):
					p = os.path.join(images_dir, f"{idx_safe}_{i}.png")
					ims[i].save(p)
					out_paths.append(os.path.relpath(p, out_dir))

				write_jsonl_line(
					manifest_fp,
					{
						"mode": "t2i",
						"row_num": row_num,
						"idx": idx_val,
						"prompt": prompt,
						"seed": seed,
						"outputs": out_paths,
						"params": {
							"steps": int(args.steps),
							"eta": float(args.eta),
							"guidance": float(args.guidance),
							"n_samples": n,
							"size": int(args.size),
						},
					},
				)
		finally:
			manifest_fp.close()
		print("Saved batch outputs to:", out_dir)
		return

	_set_seed(int(args.seed))
	u = text_enc.encode([""]).repeat(n, 1, 1)
	c = text_enc.encode([args.prompt]).repeat(n, 1, 1)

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

	ims = _vae_decode_latents(x, vae, torch_device=torch_device, scale_factor=latent_scale)
	out_paths = _split_out_paths(args.out, n)
	for im, p in zip(ims, out_paths):
		os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
		im.save(p)
		print("Saved:", p)


if __name__ == "__main__":
	main()

