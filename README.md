# Versatile Diffusion (Course Reproduction, Jittor)

> **Tsinghua Univ. — Artificial Neural Networks (ANN) Final Project**  
> This repository contains our **Jittor-based reproduction** of **Versatile Diffusion (VD)** inference, with **Torch↔Jittor case-by-case alignment** and a set of runnable multimodal pipelines.

- Paper: **Versatile Diffusion: Text, Images and Variations All in One Diffusion Model** (Xu et al., 2022)  
- Project focus: **Inference reproduction in Jittor** (weight loading/mapping, U-Net, attention/norm, DDIM sampling, CFG)  
- Status: ✅ Required pipelines (T2I / I2I / I2T) + ✅ Extra pipelines (T2T / DCG / TCG / MCG)  
- Upstream: `README_upstream.md` (optional — original repo docs)

---

## 1. What We Built

Versatile Diffusion (VD) unifies multiple generation tasks under a **shared diffusion backbone** plus **context routing**.  
Our project reproduces VD inference in **Jittor**, while reusing large ecosystem components (CLIP / VAE / Optimus) from **PyTorch** for practicality.

**Key idea of our reproduction:**
- **Jittor**: U-Net forward + DDIM sampler (+ CFG)  
- **PyTorch**: CLIP encoders (text/image), VAE decode/encode, Optimus text-VAE decode  
- **Verification**: run **the same prompt/seed/sampler config**, compare **Torch vs Jittor** outputs (qualitative + pending quantitative metrics)

> Why mixed backend? The goal is to validate the *core diffusion inference* in Jittor without re-implementing entire stacks from scratch.

---

## 2. Pipelines Supported

### Required by the course
- **T2I** (Text → Image): prompt-conditioned image generation  
- **I2I** (Image Variation): generate variants of an input image (content/style control knobs)  
- **I2T** (Image → Text): caption generation from an input image

### Extra implementations (for completeness / demo)
- **T2T** (Text → Text): text variation via VD text flow  
- **DCG** (Dual Context Generation): prompt + one reference image (dual-guided image generation)  
- **TCG** (Triple Context Generation): prompt + two images (image blender)  
- **MCG** (Multi Context Generation): prompt + up to four images (multi-image blender)

---

## 3. Setup

### 3.1 Environment
We recommend using a dedicated conda env.

```bash
conda create -n versatile-diffusion python=3.8
conda activate versatile-diffusion
pip install -r requirements.txt
```

> Notes:
>
> - Torch is required for CLIP/VAE/Optimus even in mixed-backend mode.
> - For GPU runs, make sure Jittor CUDA is properly installed/enabled.

### 3.2 Pretrained Models

Download VD checkpoints (same as upstream) and place them under `pretrained/`:

```
pretrained/
├── kl-f8.pth
├── optimus-vae.pth
├── vd-four-flow-v1-0.pth
└── vd-four-flow-v1-0-fp16.pth
```

------

## 4. Quick Start (CLI)

### 4.1 Text-to-Image (T2I) — Required

```bash
python jt_t2i.py \
  --prompt "a photo of a corgi wearing sunglasses" \
  --size 512 --steps 20 --seed 123 \
  --out outputs/jt_t2i.png
```

Common knobs:

- `--steps`, `--guidance`, `--eta`, `--seed`, `--n-samples`, `--size`
- `--use-cuda` to enable Jittor CUDA
- `--torch-device {cpu,cuda}` for torch-side modules

### 4.2 Image Variation (I2I) — Required

```bash
python jt_i2i.py \
  --image assets/demo/reg_example/benz.jpg \
  --size 512 --steps 20 --seed 20 --n-samples 2 \
  --fid-lvl 0.0 --fcs-lvl 0.5 --clr-adj Simple \
  --out outputs/jt_i2i.png
```

Interpretation of main controls:

- `--fid-lvl` ∈ [0,1]: fidelity vs variation (1 → closer to input)
- `--fcs-lvl` ∈ [0,1]: semantic (0) vs style (1) emphasis
- `--clr-adj`: `None` / `Simple` color adjustment

### 4.3 Image-to-Text (I2T) — Required

```bash
python jt_i2t.py \
  --image assets/demo/reg_example/house_by_lake.jpg \
  --n-samples 4 --temperature 1.0 \
  --out outputs/jt_i2t.txt
```

------

## 5. Extra Pipelines (Optional)

### 5.1 Text Variation (T2T)

```bash
python jt_t2t.py \
  --text "heavy arms gundam penguin mech" \
  --steps 50 --n-samples 4 --temperature 1.0 \
  --out outputs/jt_t2t.txt
```

### 5.2 Dual Context Generation (DCG): prompt + 1 image

```bash
python jt_dcg.py \
  --prompt "a watercolor painting" \
  --image assets/demo/reg_example/benz.jpg \
  --height 512 --width 512 --steps 20 \
  --textstrength 0.5 \
  --out outputs/jt_dcg.png
```

### 5.3 Triple Context Generation (TCG): prompt + 2 images

```bash
python jt_tcg.py \
  --prompt "a watercolor painting" \
  --image0 assets/demo/mcg_example/e0i0.jpg --weight0 1.0 --fcs0 5 \
  --image1 assets/demo/mcg_example/e0i1.jpg --weight1 1.0 --fcs1 5 \
  --height 512 --width 512 --steps 20 \
  --textstrength 0.5 \
  --out outputs/jt_tcg.png
```

### 5.4 Multi Context Generation (MCG): prompt + up to 4 images

```bash
python jt_mcg.py \
  --prompt "a watercolor painting" \
  --image0 assets/demo/mcg_example/e0i0.jpg --weight0 1.0 --fcs0 5 \
  --image1 assets/demo/mcg_example/e0i1.jpg --weight1 1.0 --fcs1 5 \
  --image2 assets/demo/mcg_example/e0i2.jpg --weight2 1.0 --fcs2 5 \
  --image3 assets/demo/mcg_example/e0i3.jpg --weight3 1.0 --fcs3 5 \
  --height 512 --width 512 --steps 20 \
  --textstrength 0.5 \
  --out outputs/jt_mcg.png
```

------

## 6. WebUI (Optional)

A lightweight UI that calls the pipelines via subprocess:

```bash
python jt_app.py
```

- Default port: `7861`
- Override: `JT_APP_PORT=7862 python jt_app.py`
- Enable CUDA: `JT_USE_CUDA=1 python jt_app.py`

------

## 7. Reproduction Notes (What We Verified)

We focus on **inference reproducibility** rather than re-training.

### 7.1 Torch → Jittor Weight Alignment

Main pitfalls we handled:

- parameter naming / tensor layout differences (transpose/reshape)
- dtype alignment (fp16 vs fp32)
- numerical stability details (epsilon choices; softmax precision)

### 7.2 Attention / Norm / Mask Semantics

We validated:

- LayerNorm / GroupNorm behavior differences
- broadcasting dimensions in attention blocks
- mask semantics consistency

### 7.3 DDIM + CFG Consistency

We aligned:

- DDIM coefficient computation (α_t, σ_t, etc.)
- randomness sources (seed/noise sampling)
- CFG guidance scale behavior

------

## 8. Results

### 8.1 Qualitative (Torch vs Jittor)

We provide side-by-side comparisons (used in our poster/report).  
**Convention:** Left = Torch, Right = Jittor (unless otherwise noted).

#### Text-to-Image (T2I) — required
<p align="center">
  <img src="plot_compare/figures/t2i/case_00_out0.png" width="47%">
  <img src="plot_compare/figures/t2i/case_01_out0.png" width="47%">
</p>

#### Image Variation (I2I) — required
<p align="center">
  <img src="plot_compare/figures/i2i/case_00_out0.png" width="47%">
  <img src="plot_compare/figures/i2i/case_04_out0.png" width="47%">
</p>

#### Image-to-Text (I2T) — required
<p align="center">
  <img src="plot_compare/figures/i2t/case_00.png" width="85%">
</p>

### 8.2 Extra Pipelines

#### Text-to-Text (I2T)
<p align="center">
  <img src="plot_compare/figures/t2t/case_00.png" width="85%">
</p>

#### Dual-Context Generation (DCG): text + image
<p align="center">
  <img src="plot_compare/figures/dcg/case_00_out1.png" width="85%">
</p>

#### Triple-Context Generation (TCG): text + 2 images
<p align="center">
  <img src="plot_compare/figures/tcg/case_01_out1.png" width="85%">
</p>

#### Multi-Context Generation (MCG): text + up to 4 images
<p align="center">
  <img src="plot_compare/figures/mcg/case_00_out1.png" width="85%">
</p>

## 9. Acknowledgements

This repo is based on the official Versatile Diffusion implementation by SHI-Labs.
We also acknowledge upstream components and related repos (e.g., LDM/DDPM implementations) as credited in the original repository.

------

## 10. Disclaimer

This is a **course project reproduction** for educational purposes.
It is **not** an official SHI-Labs release. For the original project, please refer to the upstream repository and official Hugging Face demo.