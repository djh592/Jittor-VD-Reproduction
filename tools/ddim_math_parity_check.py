#!/usr/bin/env python
"""Check DDIM step math parity between torch and jittor samplers.

Goal: isolate whether the brightness drift comes from jt_ddim update equations / indexing,
independent of the UNet.

We construct dummy models whose apply_model() returns a fixed epsilon tensor,
then run one or more p_sample_ddim steps and compare x_prev / pred_x0.

Run:
  conda run -n versatile-diffusion python ddim_math_parity_check.py

If this reports ~0 max_abs, jt_ddim math is consistent with torch.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="DDIM math parity (torch vs jittor)")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--index", type=int, default=None, help="DDIM index to test (default: middle)")
    args = parser.parse_args()

    import numpy as np
    import torch
    import jittor as jt

    from lib.model_zoo.diffusion_utils import make_beta_schedule
    from lib.model_zoo.ddim import DDIMSampler as TorchDDIM
    from lib.model_zoo.jt_ddim import DDIMSampler as JtDDIM

    T = int(args.timesteps)
    S = int(args.steps)
    eta = float(args.eta)

    rng = np.random.RandomState(int(args.seed))

    # Prepare schedules (use VD default linear start/end).
    betas = make_beta_schedule("linear", T, linear_start=0.00085, linear_end=0.012).astype(np.float64)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0).astype(np.float64)
    alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1]).astype(np.float64)

    # Dummy epsilon and x.
    shape = (1, 4, 64, 64)
    x0 = rng.randn(*shape).astype(np.float32)
    eps0 = rng.randn(*shape).astype(np.float32)

    class TorchDummy:
        def __init__(self):
            self.num_timesteps = T
            self.device = torch.device("cpu")
            self.betas = torch.from_numpy(betas.astype(np.float32))
            self.alphas_cumprod = torch.from_numpy(alphas_cumprod.astype(np.float32))
            self.alphas_cumprod_prev = torch.from_numpy(alphas_cumprod_prev.astype(np.float32))

        def apply_model(self, x_info, t, c_info):
            # Return fixed eps (same dtype/device as x)
            x = x_info["x"]
            return torch.from_numpy(eps0).to(x.device).to(x.dtype)

    class JtDummy:
        def __init__(self):
            self.num_timesteps = T
            self.betas = betas
            self.alphas_cumprod = alphas_cumprod
            self.alphas_cumprod_prev = alphas_cumprod_prev

        def apply_model(self, x_info, t, c_info):
            x = x_info["x"]
            e = jt.array(eps0).astype(x.dtype)
            if jt.flags.use_cuda:
                e = e.cuda()
            return e

    # Instantiate samplers.
    torch_model = TorchDummy()
    jt_model = JtDummy()

    torch_sampler = TorchDDIM(torch_model)
    jt_sampler = JtDDIM(jt_model)

    # Schedule build.
    torch_sampler.make_schedule(ddim_num_steps=S, ddim_eta=eta, verbose=False)
    jt_sampler.make_schedule(ddim_num_steps=S, ddim_eta=eta, verbose=False)

    total_steps = int(torch_sampler.ddim_timesteps.shape[0])
    idx = int(args.index) if args.index is not None else (total_steps // 2)
    if idx < 0 or idx >= total_steps:
        raise ValueError(f"--index must be in [0, {total_steps-1}]")

    # Time index mapping: in sampling loops, index counts from total_steps-1 down to 0.
    # Here we directly test a given index.
    t_scalar = int(torch_sampler.ddim_timesteps[idx])

    # Build inputs.
    x_t = torch.from_numpy(x0).to(torch.float32)
    t_t = torch.full((shape[0],), t_scalar, dtype=torch.long)

    x_j = jt.array(x0).float32()
    t_j = jt.array(np.array([t_scalar], dtype=np.int64))

    # c_info for unconditional path.
    c_info_t = {
        "conditioning": torch.zeros((1, 1, 1), dtype=torch.float32),
        "unconditional_conditioning": torch.zeros((1, 1, 1), dtype=torch.float32),
        "unconditional_guidance_scale": 1.0,
    }
    c_info_j = {
        "conditioning": jt.zeros((1, 1, 1), dtype="float32"),
        "unconditional_conditioning": jt.zeros((1, 1, 1), dtype="float32"),
        "unconditional_guidance_scale": 1.0,
    }

    x_info_t = {"x": x_t.clone()}
    x_info_j = {"x": x_j}

    with torch.no_grad():
        xprev_t, predx0_t = torch_sampler.p_sample_ddim(x_info_t, c_info_t, t_t, idx)

    xprev_j, predx0_j = jt_sampler.p_sample_ddim(x_info_j, c_info_j, t_j, idx)

    xprev_t_np = xprev_t.detach().cpu().numpy()
    predx0_t_np = predx0_t.detach().cpu().numpy()
    xprev_j_np = xprev_j.float32().numpy()
    predx0_j_np = predx0_j.float32().numpy()

    def max_abs(a, b):
        a = np.asarray(a)
        b = np.asarray(b)
        return float(np.max(np.abs(a - b)))

    print(f"[ddim-math] T={T} S={S} eta={eta} test_index={idx} t={t_scalar}")
    print(f"[ddim-math] x_prev  max_abs={max_abs(xprev_t_np, xprev_j_np):.6e}")
    print(f"[ddim-math] pred_x0 max_abs={max_abs(predx0_t_np, predx0_j_np):.6e}")


if __name__ == "__main__":
    main()
