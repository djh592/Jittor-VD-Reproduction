# Versatile Diffusion

[![Huggingface space](https://img.shields.io/badge/🤗-Huggingface%20Space-cyan.svg)](https://huggingface.co/spaces/shi-labs/Versatile-Diffusion)
[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repo hosts the official implementary of:

[Xingqian Xu](https://ifp-uiuc.github.io/), Atlas Wang, Eric Zhang, Kai Wang, and [Humphrey Shi](https://www.humphreyshi.com/home), **Versatile Diffusion: Text, Images and Variations All in One Diffusion Model**, [Paper arXiv Link](https://arxiv.org/abs/2211.08332).

## News

- **[2023.02.07]: Our new demo is up and running on [🤗Hugging Face](https://huggingface.co/spaces/shi-labs/Versatile-Diffusion)!**
- **[2023.02.07]: A major update on Versatile Diffusion's code in which model codes are better structured, and all applications are supported in a convenience WebUI.**
- [Previous]: Please see the deprecated [README](https://github.com/SHI-Labs/Versatile-Diffusion/blob/master/README_deprecated.md).

## Introduction

We built **Versatile Diffusion (VD), the first unified multi-flow multimodal diffusion framework**, as a step towards **Universal Generative AI**. Versatile Diffusion can natively support image-to-text, image-variation, text-to-image, and text-variation, and can be further extended to other applications such as semantic-style disentanglement, image-text dual-guided generation, latent image-to-text-to-image editing, and more. Future versions will support more modalities such as speech, music, video and 3D.

<p align="center">
  <img src="assets/figures/teaser.png" width="99%">
</p>

## Network and Framework

One single flow of Versatile Diffusion contains a VAE, a diffuser, and a context encoder,  and thus handles one task (e.g., text-to-image) under one data type (e.g., image) and one context type (e.g., text). The multi-flow structure of Versatile Diffusion shows in the following diagram:

<p align="center">
  <img src="assets/figures/vd_combined.png" width="99%">
</p>

According to Versatile Diffusion, we further proposed a generalized multi-flow multimodal framework with VAEs, context encoders, and diffusers containing three layers (i.e., global, data, and context layers). To involve a new multimodal task in this framework, we bring out the following requirements:

* The design of the core diffuser should contain shared global layers, swappable data, and context layers that will be correspondingly activated based on data and context types.
* The choice of VAEs should smoothly map data onto highly interpretable latent spaces.
* The choice of context encoders should jointly minimize the cross-modal statistical distance on all supported content types.


## Performance

<p align="center">
  <img src="assets/figures/qcompare1.png" width="99%">
  <img src="assets/figures/qcompare2.png" width="99%">
  <img src="assets/figures/qcompare3.png" width="99%">
</p>

## Data

We use Laion2B-en with customized data filters as our main dataset. Since Laion2B is very large and typical training is less than one epoch, we usually do not need to download the complete dataset for training. Same story for VDs.

Directory of Laion2B for our code:

```
├── data
│   └── laion2b
│       └── data
│           └── 00000.tar
│           └── 00000.parquet
│           └── 00000_stats.jsom_
│           └── 00001.tar
│           └── ...
```

These compressed data are generated with img2dataset API [official github link](https://github.com/rom1504/img2dataset).

## Setup

```
conda create -n versatile-diffusion python=3.8
conda activate versatile-diffusion
conda install pytorch==1.12.1 torchvision=0.13.1 -c pytorch
[Alternatively] pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
```

## Pretrained models

All pretrained models can be downloaded from Hugging Face [link](https://huggingface.co/shi-labs/versatile-diffusion/tree/main/pretrained_pth). The pretrained folder should include the following files:

```
├── pretrained
│   └── kl-f8.pth
│   └── optimus-vae.pth
│   └── vd-four-flow-v1-0.pth
│   └── vd-four-flow-v1-0-fp16.pth
```

Model named with **-fp16** are models with float16 parameters, which is half size of the float32 models.

## Inference

We now provide a convenience WebUI ```app.py``` that supports all applications. Start the WebUI with the following command:

```
python app.py
```

The WebUI contains the following new features:

- Improved and enhanced Image-Variation
- New Triple-Context Image Blender (support two images with optional masks + text)
- New Multi-Context Image Blender (support up to four images with optional masks + text)

The following old features have been temporarily disabled:

- I2T2I is offline. We are seeking a better way of image editing.

## Jittor Minimal T2I (Mixed Backend)

This repo also includes a minimal Text-to-Image script that uses **Jittor for UNet + DDIM sampling** and keeps **CLIP/VAE in PyTorch** (via transformers / AutoKL). This is intentional to avoid re-implementing large library stacks.

Recommended (configurable CLI):

```bash
conda run -n versatile-diffusion python jt_t2i.py --prompt "a photo of a corgi wearing sunglasses" --size 512 --steps 20 --out jt_t2i.png
```

VD v1.0-aligned defaults (matches `app.py` defaults like `steps=50`, `CFG=7.5`, `n_samples=2`, and reads model schedule from `vd_four_flow_v1-0`):

```bash
conda run -n versatile-diffusion python jt_t2i_vd1.py --prompt "a watercolor painting" --size 512 --steps 50 --n-samples 2 --out jt_t2i_vd1.png
```

Minimal example (env-var driven):

```bash
conda run -n versatile-diffusion python jt_t2i_min.py
```

Useful env vars:

- `JT_SIZE` (default `512`): image size (square)
- `JT_STEPS` (default `20`): DDIM steps
- `JT_GUIDANCE` (default `7.5`): CFG scale
- `JT_SEED` (default `123`)
- `JT_PROMPT` (prompt string)
- `JT_OUT` (default `jt_t2i_min.png`)
- `JT_VD_CKPT` (override VD checkpoint path)
- `JT_VAE_PTH` (override VAE checkpoint path, default `pretrained/kl-f8.pth`)

Performance / stability:

- By default, the script disables Jittor lazy execution to avoid "fast progress then stall" behavior. Set `JT_LAZY=1` to re-enable.
- On **CPU**, UNet runs in **float32** by default (Jittor CPU matmul typically supports float32 only). On **CUDA** (`JT_USE_CUDA=1`), the script can use fp16 VD checkpoints by default.

## Jittor Image-Variation (Mixed Backend)

Image-Variation (img2img-style) is also available as a CLI:

```bash
conda run -n versatile-diffusion python jt_i2i.py --image assets/demo/reg_example/benz.jpg --size 512 --steps 20 --strength 0.5 --out jt_i2i.png
```

- `--strength` controls how much noise is added (higher = more variation).

## Jittor Dual-Context (Text + Image) (Mixed Backend)

Dual-Context generation (one prompt + one reference image):

```bash
conda run -n versatile-diffusion python jt_dcg.py --prompt "a watercolor painting" --image assets/demo/reg_example/benz.jpg --size 512 --steps 20 --out jt_dcg.png
```

Implementation note (MVP): the script concatenates CLIP text tokens and CLIP image tokens along the sequence dimension and feeds them as a single cross-attention context.

## Jittor Triple-Context (Text + 2 Images) (Mixed Backend)

Triple-Context generation (one prompt + up to two reference images):

```bash
conda run -n versatile-diffusion python jt_tcg.py --prompt "a watercolor painting" --image1 assets/demo/mcg_example/e0i0.jpg --image2 assets/demo/mcg_example/e0i1.jpg --size 512 --steps 20 --out jt_tcg.png
```

Implementation note (MVP): the script concatenates all available CLIP token sequences (text + image1 + image2) along the sequence dimension and feeds them as a single cross-attention context.

## Jittor Multi-Context (Multiple Text/Image Inputs) (Mixed Backend)

Multi-Context generation supports multiple `--text` and `--image` arguments (MVP: total contexts limited to a small number):

```bash
conda run -n versatile-diffusion python jt_mcg.py --text "a watercolor painting" --image assets/demo/mcg_example/e0i0.jpg --image assets/demo/mcg_example/e0i1.jpg --size 512 --steps 20 --out jt_mcg.png
```

Implementation note (MVP): same as above, tokens are concatenated along the sequence dimension and used as one cross-attention context.

## Gallery

Text-to-Image

<p align="center">
  <img src="assets/figures/gallary_t2i.png" width="80%">
</p>

Image-Variation

<p align="center">
  <img src="assets/figures/gallary_i2i_1.png" width="80%">
</p>

Image-Variation with Semantic Focus

<p align="center">
  <img src="assets/figures/gallary_i2i_2.png" width="80%">
</p>

Dual-guided

<p align="center">
  <img src="assets/figures/gallary_dual_guided.png" width="80%">
</p>

## Citation

```
@article{xu2022versatile,
	title        = {Versatile Diffusion: Text, Images and Variations All in One Diffusion Model},
	author       = {Xingqian Xu, Zhangyang Wang, Eric Zhang, Kai Wang, Humphrey Shi},
	year         = 2022,
	url          = {https://arxiv.org/abs/2211.08332},
	eprint       = {2211.08332},
	archiveprefix = {arXiv},
	primaryclass = {cs.CV}
}
```

## Acknowledgement

Part of the codes reorganizes/reimplements code from the following repositories: [LDM official Github](https://github.com/CompVis/latent-diffusion), which also oriented from [DDPM official Github](https://github.com/lucidrains/denoising-diffusion-pytorch).
