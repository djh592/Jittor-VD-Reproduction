#!/usr/bin/env python
import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from lib.batch_io import compute_seed, ensure_dir, iter_csv_rows, open_manifest, row_get, sanitize_id, write_jsonl_line


def _load_sd_prefix(pth_path: str, prefix: str) -> dict:
	import torch

	sd_full = torch.load(pth_path, map_location="cpu")
	sd = {}
	for k, v in sd_full.items():
		if k.startswith(prefix):
			sd[k[len(prefix) :]] = v
	return sd


def _torch_device_from_args(use_cuda: bool, torch_device: Optional[str]) -> str:
	if torch_device is not None:
		return torch_device
	try:
		import torch

		return "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
	except Exception:
		return "cpu"


def _pil_to_tensor_01(pil_im):
	import torch
	import torchvision.transforms.functional as TF

	return TF.to_tensor(pil_im).unsqueeze(0)  # [1,3,H,W] in [0,1]


def _decode_latents_with_torch_vae(vae, latents_jt, scale_factor: float, torch_device: str):
	import numpy as np
	import torch

	z = torch.from_numpy(latents_jt.numpy()).to(torch_device).float()
	z = z / float(scale_factor)
	with torch.no_grad():
		img = vae.decode(z)
	# AutoencoderKL.decode() in this repo returns values in [0, 1].
	img = img.clamp(0.0, 1.0)
	img = img.detach().cpu().numpy()
	img = (img.transpose(0, 2, 3, 1) * 255.0).round().clip(0, 255).astype(np.uint8)
	return img


def _build_torch_vae(vae_pth: str, torch_device: str):
	from easydict import EasyDict as edict
	from lib.cfg_helper import model_cfg_bank
	from lib.model_zoo.common.get_model import get_model as get_torch_model

	cfg = model_cfg_bank()("autokl_v1")
	cfg = edict(cfg)
	cfg.pth = vae_pth
	cfg.strict_sd = False
	vae = get_torch_model()(cfg, verbose=False)
	vae.eval().to(torch_device)
	return vae


def adjust_rank(x_torch, rank: int):
	"""Torch-only PCA rank adjustment used by app.py focus slider."""
	import torch

	if rank <= 0:
		return x_torch
	if rank >= x_torch.shape[0]:
		return x_torch
	u, s, v = torch.pca_lowrank(x_torch, q=rank, center=True)
	x_approx = u @ torch.diag(s) @ v.T
	return x_approx


@dataclass
class ContextInfo:
	type: str
	conditioning: object
	unconditional_conditioning: object
	unconditional_guidance_scale: float
	ratio: float

	def to_sampler_dict(self) -> Dict:
		return {
			"type": self.type,
			"conditioning": self.conditioning,
			"unconditional_conditioning": self.unconditional_conditioning,
			"unconditional_guidance_scale": float(self.unconditional_guidance_scale),
			"ratio": float(self.ratio),
		}


def main():
	parser = argparse.ArgumentParser(
		description="Versatile Diffusion v1.0 Dual-Context Generation (mixed backend: Jittor image diffuser+DDIM, torch CLIP enc + VAE decode)"
	)
	# Defaults align with app.py dcg example
	parser.add_argument("--prompt", default="a red vintage car parked on the street")
	parser.add_argument("--image", default="reg_example/benz.jpg")
	parser.add_argument("--textstrength", type=float, default=0.5)
	parser.add_argument("--fcs-lvl", type=int, default=5, help="focus slider; adjusts local token rank")

	parser.add_argument("--steps", type=int, default=50)
	parser.add_argument("--guidance", type=float, default=7.5)
	parser.add_argument("--eta", type=float, default=0.0)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--n-samples", type=int, default=1)
	parser.add_argument("--height", type=int, default=512)
	parser.add_argument("--width", type=int, default=512)

	parser.add_argument("--vd-ckpt", default="pretrained/vd-four-flow-v1-0.pth")
	parser.add_argument("--vae-pth", default="pretrained/kl-f8.pth")
	parser.add_argument("--out", default="outputs/jt_app_examples/dcg/jt_dcg.png")

	# CSV batch mode
	parser.add_argument("--csv", help="CSV with columns like idx,img_path,prompt for DCG")
	parser.add_argument("--out-dir", default=None, help="Batch output dir (default: dirname(--out))")
	parser.add_argument("--start-row", type=int, default=0)
	parser.add_argument("--max-rows", type=int, default=None)
	parser.add_argument("--base-seed", type=int, default=0)
	parser.add_argument("--csv-idx-col", default="idx")
	parser.add_argument("--csv-img-col", default="img_path")
	parser.add_argument("--csv-prompt-col", default="prompt")
	parser.add_argument("--append-manifest", action="store_true")

	parser.add_argument("--use-cuda", action="store_true")
	parser.add_argument("--torch-device", default=None, choices=["cpu", "cuda"])

	args = parser.parse_args()

	os.environ["VD_BACKEND"] = "jittor"
	os.environ.setdefault("HF_HUB_OFFLINE", "1")
	os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

	import numpy as np
	import jittor as jt
	from PIL import Image

	jt.flags.lazy_execution = 0
	if args.use_cuda:
		jt.flags.use_cuda = 1

	torch_device = _torch_device_from_args(args.use_cuda, args.torch_device)

	from easydict import EasyDict as edict
	from lib.cfg_helper import model_cfg_bank
	from lib.model_zoo import get_model
	from lib.model_zoo.jt_ddim import DDIMSampler
	from lib.model_zoo.jt_openaimodel import timestep_embedding
	from lib.model_zoo.jt_diffusion_utils import make_beta_schedule

	cfgm = model_cfg_bank()("vd_four_flow_v1-0")
	beta_linear_start = float(cfgm.args.get("beta_linear_start", 0.00085))
	beta_linear_end = float(cfgm.args.get("beta_linear_end", 0.012))
	timesteps = int(cfgm.args.get("timesteps", 1000))

	# Resolve configs
	image_diffuser_cfg = None
	text_ctx_cfg = None
	image_ctx_cfg = None
	for name, subcfg in cfgm.args.diffuser_cfg_list:
		if name == "image":
			image_diffuser_cfg = subcfg
	for name, subcfg in cfgm.args.ctx_cfg_list:
		if name == "text":
			text_ctx_cfg = subcfg
		elif name == "image":
			image_ctx_cfg = subcfg
	if image_diffuser_cfg is None or text_ctx_cfg is None or image_ctx_cfg is None:
		raise RuntimeError("Failed to resolve required configs from vd_four_flow_v1-0")

	# Build encoders
	text_ctx_cfg = edict(text_ctx_cfg)
	text_ctx_cfg.args = edict(text_ctx_cfg.get("args", {}))
	text_ctx_cfg.args.local_files_only = True
	text_ctx_cfg.args.torch_device = torch_device
	text_enc = get_model()(text_ctx_cfg)

	image_ctx_cfg = edict(image_ctx_cfg)
	image_ctx_cfg.args = edict(image_ctx_cfg.get("args", {}))
	image_ctx_cfg.args.local_files_only = True
	image_ctx_cfg.args.torch_device = torch_device
	image_enc = get_model()(image_ctx_cfg)

	# Build UNets: base image UNet + text-context-only UNet
	image_unet_cfg = edict(image_diffuser_cfg)
	image_unet_cfg.args = edict(image_unet_cfg.get("args", {}))
	image_unet_cfg.args.parts = ["global", "data", "context"]
	image_unet = get_model()(image_unet_cfg)
	image_unet.eval()
	image_unet.load_state_dict(_load_sd_prefix(args.vd_ckpt, prefix="diffuser.image."))

	text_ctx_unet_cfg = edict(image_diffuser_cfg)
	text_ctx_unet_cfg.args = edict(text_ctx_unet_cfg.get("args", {}))
	text_ctx_unet_cfg.args.parts = ["context"]
	text_ctx_unet = get_model()(text_ctx_unet_cfg)
	text_ctx_unet.eval()
	# Load only text.context_blocks.* into context-only UNet.
	text_ctx_sd_raw = _load_sd_prefix(args.vd_ckpt, prefix="diffuser.text.context_blocks.")
	text_ctx_sd = {f"context_blocks.{k}": v for k, v in text_ctx_sd_raw.items()}
	text_ctx_unet.load_state_dict(text_ctx_sd)

	class DiffusionWrapper(jt.nn.Module):
		def __init__(self, base_unet, text_ctx_unet):
			super().__init__()
			self.base_unet = base_unet
			self.text_ctx_unet = text_ctx_unet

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
			# Fallback single-context path.
			return self.base_unet(x_info["x"], t, c_info["c"])

		def apply_model_multicontext(self, x_info, t, c_info_list: List[Dict]):
			# Full forward using the model's internal orders (matches UNetModel2D_Next.execute)
			# but with context-layer mixing across multiple contexts.
			hs = []
			x = x_info["x"]
			model = self.base_unet
			t_emb = timestep_embedding(t, model.model_channels, repeat_only=False)
			try:
				t_emb = t_emb.cast(x.dtype)
			except Exception:
				pass
			try:
				w = model.time_embed[0].weight
				t_emb = t_emb.cast(w.dtype)
			except Exception:
				pass
			emb = model.time_embed(t_emb)

			d_iter = iter(model.data_blocks)
			ctx_iters = {
				"image": iter(model.context_blocks),
				"text": iter(self.text_ctx_unet.context_blocks),
			}

			h = x
			for ltype in model.i_order:
				if ltype == "d":
					h = next(d_iter)(h, emb, None)
				elif ltype == "c":
					modules = []
					contexts = []
					ratios = []
					for c_info in c_info_list:
						c_type = c_info.get("type")
						if c_type not in ctx_iters:
							raise ValueError(f"Unknown context type: {c_type}")
						modules.append(next(ctx_iters[c_type]))
						contexts.append(c_info["c"])
						ratios.append(float(c_info.get("ratio", 1.0)))
					rsum = sum(ratios) if ratios else 1.0
					if rsum == 0:
						rsum = 1.0
					out = 0
					for m, c, r in zip(modules, contexts, ratios):
						out = out + m(h, emb, c) * (r / rsum)
					h = out
				elif ltype == "save_hidden_feature":
					hs.append(h)
				else:
					raise ValueError(f"Unknown layer type token: {ltype}")

			for ltype in model.m_order:
				if ltype == "d":
					h = next(d_iter)(h, emb, None)
				elif ltype == "c":
					modules = []
					contexts = []
					ratios = []
					for c_info in c_info_list:
						c_type = c_info.get("type")
						modules.append(next(ctx_iters[c_type]))
						contexts.append(c_info["c"])
						ratios.append(float(c_info.get("ratio", 1.0)))
					rsum = sum(ratios) if ratios else 1.0
					if rsum == 0:
						rsum = 1.0
					out = 0
					for m, c, r in zip(modules, contexts, ratios):
						out = out + m(h, emb, c) * (r / rsum)
					h = out
				else:
					raise ValueError(f"Unknown layer type token: {ltype}")

			for ltype in model.o_order:
				if ltype == "load_hidden_feature":
					h = jt.concat([h, hs.pop()], dim=1)
				elif ltype == "d":
					h = next(d_iter)(h, emb, None)
				elif ltype == "c":
					modules = []
					contexts = []
					ratios = []
					for c_info in c_info_list:
						c_type = c_info.get("type")
						modules.append(next(ctx_iters[c_type]))
						contexts.append(c_info["c"])
						ratios.append(float(c_info.get("ratio", 1.0)))
					rsum = sum(ratios) if ratios else 1.0
					if rsum == 0:
						rsum = 1.0
					out = 0
					for m, c, r in zip(modules, contexts, ratios):
						out = out + m(h, emb, c) * (r / rsum)
					h = out
				else:
					raise ValueError(f"Unknown layer type token: {ltype}")

			return h

	# Build sampler
	sampler = DDIMSampler(DiffusionWrapper(image_unet, text_ctx_unet))

	n = int(args.n_samples)
	shape = [n, 4, args.height // 8, args.width // 8]
	vae = _build_torch_vae(args.vae_pth, torch_device=torch_device)
	scale_factor = float(cfgm.args.get("scale_factor", 0.18215))

	def _set_seed(seed: int):
		np.random.seed(int(seed))
		jt.set_global_seed(int(seed) + 100)
		try:
			import torch

			torch.manual_seed(int(seed) + 100)
		except Exception:
			pass

	def _run_one(image_path: str, prompt: str, *, seed: int):
		_set_seed(seed)
		u_t = text_enc.encode([""]).repeat(n, 1, 1)
		c_t = text_enc.encode([prompt]).repeat(n, 1, 1)

		ref_pil = Image.open(image_path).convert("RGB")
		ci = image_enc.encode([ref_pil])
		if int(args.fcs_lvl) > 0:
			import torch

			ci_t = torch.from_numpy(ci.numpy())
			g, l = ci_t[:, :1], ci_t[:, 1:]
			l = adjust_rank(l[0], rank=int(args.fcs_lvl)).unsqueeze(0)
			ci_t = torch.cat([g, l], dim=1)
			ci = jt.array(ci_t.numpy())
		ui = jt.zeros_like(ci)
		ci = ci.repeat(n, 1, 1)
		ui = ui.repeat(n, 1, 1)

		textstrength = float(args.textstrength)
		textstrength = max(0.0, min(1.0, textstrength))
		c_info_list = []
		if textstrength > 0:
			c_info_list.append(
				ContextInfo(
					type="text",
					conditioning=c_t,
					unconditional_conditioning=u_t,
					unconditional_guidance_scale=float(args.guidance),
					ratio=textstrength,
				).to_sampler_dict()
			)
		c_info_list.append(
			ContextInfo(
				type="image",
				conditioning=ci,
				unconditional_conditioning=ui,
				unconditional_guidance_scale=float(args.guidance),
				ratio=1.0 - textstrength,
			).to_sampler_dict()
		)

		x, _ = sampler.sample_multicontext(
			steps=int(args.steps),
			shape=shape,
			x_info={"type": "image"},
			c_info_list=c_info_list,
			eta=float(args.eta),
			verbose=False,
		)

		imgs = _decode_latents_with_torch_vae(vae, x, scale_factor=scale_factor, torch_device=torch_device)
		return imgs

	def _split_out_paths(out: str, n_paths: int) -> List[str]:
		if n_paths <= 1:
			return [out]
		root, ext = os.path.splitext(out)
		if ext == "":
			ext = ".png"
		return [f"{root}_{i}{ext}" for i in range(n_paths)]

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
				prompt = row_get(row, args.csv_prompt_col, default=args.prompt)
				seed = compute_seed(row=row, base_seed=int(args.base_seed), idx_value=idx_val, row_num=row_num)

				imgs = _run_one(img_path, prompt, seed=seed)
				out_paths = []
				from PIL import Image as PILImage
				for i in range(n):
					p = os.path.join(images_dir, f"{idx_safe}_{i}.png")
					PILImage.fromarray(imgs[i]).save(p)
					out_paths.append(os.path.relpath(p, out_dir))

				write_jsonl_line(
					manifest_fp,
					{
						"mode": "dcg",
						"row_num": row_num,
						"idx": idx_val,
						"img_path": img_path,
						"prompt": prompt,
						"seed": seed,
						"outputs": out_paths,
						"params": {
							"steps": int(args.steps),
							"eta": float(args.eta),
							"guidance": float(args.guidance),
							"n_samples": n,
							"height": int(args.height),
							"width": int(args.width),
							"textstrength": float(args.textstrength),
							"fcs_lvl": int(args.fcs_lvl),
						},
					},
				)
		finally:
			manifest_fp.close()
		print("Saved batch outputs to:", out_dir)
		return

	imgs = _run_one(args.image, args.prompt, seed=int(args.seed))
	out_paths = _split_out_paths(args.out, n)
	os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
	from PIL import Image as PILImage
	for i, p in enumerate(out_paths):
		os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
		PILImage.fromarray(imgs[i]).save(p)
		print("Saved:", p)


if __name__ == "__main__":
	main()
