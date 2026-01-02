#!/usr/bin/env python
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="Torch-backend baseline T2I (align with app.py)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-samples", type=int, default=2)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--fp16", action="store_true", help="Match app.py fp16 path (loads fp16 ckpt + net.half())")
    parser.add_argument("--offline", action="store_true", default=True, help="Force HF offline mode")
    parser.add_argument("--online", action="store_true", help="Allow HF downloads")
    parser.add_argument("--out", default="outputs/torch_app_examples/t2i/app_t2i.png")
    args = parser.parse_args()

    if args.online:
        args.offline = False

    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    # Force original torch registry.
    os.environ["VD_BACKEND"] = "torch"

    import numpy as np
    import torch
    import torchvision.transforms as tvtrans

    from lib.cfg_helper import model_cfg_bank
    from lib.model_zoo import get_model
    from lib.model_zoo.ddim import DDIMSampler

    if args.size % 8 != 0:
        raise ValueError("--size must be divisible by 8")

    prompt = args.prompt
    seed = int(args.seed)
    n_samples = int(args.n_samples)
    h = w = int(args.size)

    print(f"[torch-baseline] device={('cuda' if torch.cuda.is_available() else 'cpu')} fp16={bool(args.fp16)}")
    print(f"[torch-baseline] prompt={prompt!r} seed={seed} samples={n_samples} steps={int(args.steps)} eta={float(args.eta)} cfg={float(args.guidance)}")

    cfgm = model_cfg_bank()("vd_four_flow_v1-0")
    print("[torch-baseline] building model...")
    net = get_model()(cfgm)
    net.eval()

    ckpt = "pretrained/vd-four-flow-v1-0-fp16.pth" if args.fp16 else "pretrained/vd-four-flow-v1-0.pth"
    print(f"[torch-baseline] loading ckpt: {ckpt}")
    sd = torch.load(ckpt, map_location="cpu")
    net.load_state_dict(sd, strict=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net.to(device)
    if args.fp16:
        # Match app.py: set ctx fp16 flags if present and half the whole net.
        try:
            net.ctx["text"].fp16 = True
            net.ctx["image"].fp16 = True
        except Exception:
            pass
        net = net.half()

    sampler = DDIMSampler(net)

    u = net.ctx_encode([""], which="text").repeat(n_samples, 1, 1)
    c = net.ctx_encode([prompt], which="text").repeat(n_samples, 1, 1)

    shape = [n_samples, 4, h // 8, w // 8]

    np.random.seed(seed)
    torch.manual_seed(seed + 100)

    print("[torch-baseline] sampling...")
    with torch.no_grad():
        x, _ = sampler.sample(
            steps=int(args.steps),
            x_info={"type": "image"},
            c_info={
                "type": "text",
                "conditioning": c,
                "unconditional_conditioning": u,
                "unconditional_guidance_scale": float(args.guidance),
            },
            shape=shape,
            verbose=False,
            eta=float(args.eta),
        )
        im = net.vae_decode(x, which="image").clamp(0, 1)

    for i in range(min(n_samples, 8)):
        ti = im[i]
        sat_hi = (ti > 0.98).float().mean().item()
        sat_lo = (ti < 0.02).float().mean().item()
        ch_mean = ti.mean(dim=(1, 2)).cpu().numpy()
        ch_std = ti.std(dim=(1, 2)).cpu().numpy()
        print(
            f"[torch-image][{i}] mean={ti.mean().item():.6f} std={ti.std().item():.6f} "
            f"min={ti.min().item():.6f} max={ti.max().item():.6f} sat_hi={sat_hi:.6f} sat_lo={sat_lo:.6f} "
            f"ch_mean={ch_mean} ch_std={ch_std}"
        )

    root, ext = os.path.splitext(args.out)
    if not ext:
        ext = ".png"
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for i in range(n_samples):
        out_path = f"{root}_{i}{ext}" if n_samples > 1 else f"{root}{ext}"
        tvtrans.ToPILImage()(im[i].cpu()).save(out_path)
        print("Saved", out_path)


if __name__ == "__main__":
    main()
