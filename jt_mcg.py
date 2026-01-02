#!/usr/bin/env python
import argparse
import os
from typing import List, Optional

from lib.batch_io import compute_seed, ensure_dir, iter_csv_rows, open_manifest, row_get, sanitize_id, try_float, try_int, write_jsonl_line


def _torch_device_from_args(use_cuda: bool, torch_device: Optional[str]) -> str:
	if torch_device is not None:
		return torch_device
	try:
		import torch

		return "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
	except Exception:
		return "cpu"


def _load_sd_prefix(pth_path: str, prefix: str) -> dict:
	import torch

	sd_full = torch.load(pth_path, map_location="cpu")
	sd = {}
	for k, v in sd_full.items():
		if k.startswith(prefix):
			sd[k[len(prefix) :]] = v
	return sd


def adjust_rank(x_torch, rank: int):
	import torch

	if rank <= 0:
		return x_torch
	if rank >= x_torch.shape[0]:
		return x_torch
	u, s, v = torch.pca_lowrank(x_torch, q=rank, center=True)
	x_approx = u @ torch.diag(s) @ v.T
	return x_approx


def _decode_latents_with_torch_vae(vae, latents_jt, scale_factor: float, torch_device: str):
	import numpy as np
	import torch

	z = torch.from_numpy(latents_jt.numpy()).to(torch_device).float()
	z = z / float(scale_factor)
	with torch.no_grad():
		img = vae.decode(z)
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


def _build_pipeline(vd_ckpt: str, torch_device: str):
	import numpy as np
	import jittor as jt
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

	image_unet_cfg = edict(image_diffuser_cfg)
	image_unet_cfg.args = edict(image_unet_cfg.get("args", {}))
	image_unet_cfg.args.parts = ["global", "data", "context"]
	image_unet = get_model()(image_unet_cfg)
	image_unet.eval()
	image_unet.load_state_dict(_load_sd_prefix(vd_ckpt, prefix="diffuser.image."))

	text_ctx_unet_cfg = edict(image_diffuser_cfg)
	text_ctx_unet_cfg.args = edict(text_ctx_unet_cfg.get("args", {}))
	text_ctx_unet_cfg.args.parts = ["context"]
	text_ctx_unet = get_model()(text_ctx_unet_cfg)
	text_ctx_unet.eval()
	text_ctx_sd_raw = _load_sd_prefix(vd_ckpt, prefix="diffuser.text.context_blocks.")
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
			return self.base_unet(x_info["x"], t, c_info["c"])

		def apply_model_multicontext(self, x_info, t, c_info_list: List[dict]):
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

	sampler = DDIMSampler(DiffusionWrapper(image_unet, text_ctx_unet))
	return sampler, text_enc, image_enc


def _encode_images(image_enc, image_paths: List[Optional[str]], weights: List[float], fcs: List[int]):
	import jittor as jt
	import torch
	from PIL import Image

	feats = []
	for p, w, r in zip(image_paths, weights, fcs):
		if not p:
			continue
		im = Image.open(p).convert("RGB")
		ci = image_enc.encode([im])
		if int(r) > 0:
			ci_t = torch.from_numpy(ci.numpy())
			g, l = ci_t[:, :1], ci_t[:, 1:]
			l = adjust_rank(l[0], rank=int(r)).unsqueeze(0)
			ci_t = torch.cat([g, l], dim=1)
			ci = jt.array(ci_t.numpy())
		feats.append(ci * float(w))
	if not feats:
		return None
	return jt.concat(feats, dim=1)


def main():
	parser = argparse.ArgumentParser(
		description="Versatile Diffusion v1.0 Multi-Context Generation (mcg): up to 4 image contexts + optional text context"
	)
	# app mcg example uses 4 images; weights+focus per image.
	parser.add_argument("--image0", default="reg_example/benz.jpg")
	parser.add_argument("--weight0", type=float, default=1.0)
	parser.add_argument("--fcs0", type=int, default=5)
	parser.add_argument("--image1", default="reg_example/train.jpg")
	parser.add_argument("--weight1", type=float, default=1.0)
	parser.add_argument("--fcs1", type=int, default=5)
	parser.add_argument("--image2", default="reg_example/church.jpg")
	parser.add_argument("--weight2", type=float, default=1.0)
	parser.add_argument("--fcs2", type=int, default=5)
	parser.add_argument("--image3", default="reg_example/tiger.jpg")
	parser.add_argument("--weight3", type=float, default=1.0)
	parser.add_argument("--fcs3", type=int, default=5)

	parser.add_argument("--prompt", default="a car")
	parser.add_argument("--textstrength", type=float, default=0.5)

	parser.add_argument("--steps", type=int, default=50)
	parser.add_argument("--guidance", type=float, default=7.5)
	parser.add_argument("--eta", type=float, default=0.0)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--n-samples", type=int, default=1)
	parser.add_argument("--height", type=int, default=512)
	parser.add_argument("--width", type=int, default=512)

	parser.add_argument("--vd-ckpt", default="pretrained/vd-four-flow-v1-0.pth")
	parser.add_argument("--vae-pth", default="pretrained/kl-f8.pth")
	parser.add_argument("--out", default="outputs/jt_app_examples/mcg/jt_mcg.png")

	# CSV batch mode (expects image0..image3 style columns)
	parser.add_argument(
		"--csv",
		help="CSV with columns like idx,image0..image3,prompt (and optional weight*/fcs*/textstrength)",
	)
	parser.add_argument("--out-dir", default=None, help="Batch output dir (default: dirname(--out))")
	parser.add_argument("--start-row", type=int, default=0)
	parser.add_argument("--max-rows", type=int, default=None)
	parser.add_argument("--base-seed", type=int, default=0)
	parser.add_argument("--csv-idx-col", default="idx")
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

	sampler, text_enc, image_enc = _build_pipeline(args.vd_ckpt, torch_device=torch_device)
	vae = _build_torch_vae(args.vae_pth, torch_device=torch_device)
	from lib.cfg_helper import model_cfg_bank
	scale_factor = float(model_cfg_bank()("vd_four_flow_v1-0").args.get("scale_factor", 0.18215))

	def _set_seed(seed: int):
		np.random.seed(int(seed))
		jt.set_global_seed(int(seed) + 100)
		try:
			import torch

			torch.manual_seed(int(seed) + 100)
		except Exception:
			pass

	def _split_out_paths(out: str, n_paths: int) -> List[str]:
		if n_paths <= 1:
			return [out]
		root, ext = os.path.splitext(out)
		if ext == "":
			ext = ".png"
		return [f"{root}_{i}{ext}" for i in range(n_paths)]

	def _run_one(image_paths: List[str], weights: List[float], fcs: List[int], prompt: str, *, textstrength: float, seed: int):
		_set_seed(seed)
		n = int(args.n_samples)
		shape = [n, 4, args.height // 8, args.width // 8]

		textstrength = max(0.0, min(1.0, float(textstrength)))
		c_info_list = []
		if textstrength > 0:
			u_t = text_enc.encode([""]).repeat(n, 1, 1)
			c_t = text_enc.encode([prompt]).repeat(n, 1, 1)
			c_info_list.append(
				{
					"type": "text",
					"conditioning": c_t,
					"unconditional_conditioning": u_t,
					"unconditional_guidance_scale": float(args.guidance),
					"ratio": textstrength,
				}
			)

		cis = _encode_images(image_enc, image_paths, weights, fcs)
		if cis is None:
			raise RuntimeError("At least one image context is required")
		uis = jt.zeros_like(cis)
		cis = cis.repeat(n, 1, 1)
		uis = uis.repeat(n, 1, 1)
		c_info_list.append(
			{
				"type": "image",
				"conditioning": cis,
				"unconditional_conditioning": uis,
				"unconditional_guidance_scale": float(args.guidance),
				"ratio": 1.0 - textstrength,
			}
		)

		x, _ = sampler.sample_multicontext(
			steps=int(args.steps),
			shape=shape,
			x_info={"type": "image"},
			c_info_list=c_info_list,
			eta=float(args.eta),
			verbose=False,
		)

		return _decode_latents_with_torch_vae(vae, x, scale_factor=scale_factor, torch_device=torch_device)

	if args.csv:
		out_dir = args.out_dir or (os.path.dirname(args.out) or ".")
		images_dir = os.path.join(out_dir, "images")
		ensure_dir(images_dir)
		manifest_fp = open_manifest(out_dir, append=bool(args.append_manifest))
		try:
			for row_num, row in iter_csv_rows(args.csv, start_row=int(args.start_row), max_rows=args.max_rows):
				idx_val = row_get(row, args.csv_idx_col, default=str(row_num))
				idx_safe = sanitize_id(idx_val)
				prompt = row_get(row, "prompt", default=args.prompt)
				textstrength = try_float(row_get(row, "textstrength"), float(args.textstrength))

				paths = [
					row_get(row, "image0", default=args.image0),
					row_get(row, "image1", default=args.image1),
					row_get(row, "image2", default=args.image2),
					row_get(row, "image3", default=args.image3),
				]
				weights = [
					try_float(row_get(row, "weight0"), float(args.weight0)),
					try_float(row_get(row, "weight1"), float(args.weight1)),
					try_float(row_get(row, "weight2"), float(args.weight2)),
					try_float(row_get(row, "weight3"), float(args.weight3)),
				]
				fcs = [
					try_int(row_get(row, "fcs0"), int(args.fcs0)),
					try_int(row_get(row, "fcs1"), int(args.fcs1)),
					try_int(row_get(row, "fcs2"), int(args.fcs2)),
					try_int(row_get(row, "fcs3"), int(args.fcs3)),
				]

				seed = compute_seed(row=row, base_seed=int(args.base_seed), idx_value=idx_val, row_num=row_num)
				imgs = _run_one(paths, [float(w) for w in weights], [int(r) for r in fcs], prompt, textstrength=float(textstrength), seed=seed)

				out_paths = []
				for i in range(int(args.n_samples)):
					p = os.path.join(images_dir, f"{idx_safe}_{i}.png")
					Image.fromarray(imgs[i]).save(p)
					out_paths.append(os.path.relpath(p, out_dir))

				write_jsonl_line(
					manifest_fp,
					{
						"mode": "mcg",
						"row_num": row_num,
						"idx": idx_val,
						"prompt": prompt,
						"seed": seed,
						"inputs": {
							"image0": paths[0],
							"image1": paths[1],
							"image2": paths[2],
							"image3": paths[3],
							"weight0": float(weights[0]),
							"weight1": float(weights[1]),
							"weight2": float(weights[2]),
							"weight3": float(weights[3]),
							"fcs0": int(fcs[0]),
							"fcs1": int(fcs[1]),
							"fcs2": int(fcs[2]),
							"fcs3": int(fcs[3]),
							"textstrength": float(textstrength),
						},
						"outputs": out_paths,
						"params": {
							"steps": int(args.steps),
							"eta": float(args.eta),
							"guidance": float(args.guidance),
							"n_samples": int(args.n_samples),
							"height": int(args.height),
							"width": int(args.width),
						},
					},
				)
		finally:
			manifest_fp.close()
		print("Saved batch outputs to:", out_dir)
		return

	paths = [args.image0, args.image1, args.image2, args.image3]
	weights = [float(args.weight0), float(args.weight1), float(args.weight2), float(args.weight3)]
	fcs = [int(args.fcs0), int(args.fcs1), int(args.fcs2), int(args.fcs3)]
	imgs = _run_one(paths, weights, fcs, args.prompt, textstrength=float(args.textstrength), seed=int(args.seed))
	out_paths = _split_out_paths(args.out, int(args.n_samples))
	for i, p in enumerate(out_paths):
		os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
		Image.fromarray(imgs[i]).save(p)
		print("Saved:", p)


if __name__ == "__main__":
	main()
