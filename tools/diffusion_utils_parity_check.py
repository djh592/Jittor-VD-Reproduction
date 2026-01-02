#!/usr/bin/env python
"""Parity checks for diffusion helper functions (torch vs jittor).

This script is meant to quickly rule out schedule / embedding / indexing issues.
Run inside the conda env:
  conda run -n versatile-diffusion python diffusion_utils_parity_check.py

Optional knobs:
  --timesteps 1000 --ddim-steps 50 --seed 0
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="Parity check: diffusion utils (torch vs jittor)")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import numpy as np
    import torch
    import jittor as jt

    from lib.model_zoo.diffusion_utils import (
        make_beta_schedule as torch_make_beta_schedule,
        make_ddim_timesteps as torch_make_ddim_timesteps,
        make_ddim_sampling_parameters as torch_make_ddim_sampling_parameters,
        extract_into_tensor as torch_extract_into_tensor,
        timestep_embedding as torch_timestep_embedding,
    )
    from lib.model_zoo.jt_diffusion_utils import (
        make_beta_schedule as jt_make_beta_schedule,
        make_ddim_timesteps as jt_make_ddim_timesteps,
        make_ddim_sampling_parameters as jt_make_ddim_sampling_parameters,
        extract_into_tensor as jt_extract_into_tensor,
        timestep_embedding as jt_timestep_embedding,
    )

    T = int(args.timesteps)
    S = int(args.ddim_steps)
    rng = np.random.RandomState(int(args.seed))

    def max_abs(a, b):
        a = np.asarray(a)
        b = np.asarray(b)
        return float(np.max(np.abs(a - b)))

    print(f"[parity] timesteps={T} ddim_steps={S} seed={int(args.seed)}")

    # 1) beta schedules
    for sched in ["linear", "cosine", "sqrt_linear", "sqrt"]:
        bt = torch_make_beta_schedule(sched, T)
        bj = jt_make_beta_schedule(sched, T)
        d = max_abs(bt, bj)
        print(f"[beta] schedule={sched:11s} max_abs={d:.6e}")

    # Use linear schedule (VD default) for downstream checks.
    betas = torch_make_beta_schedule("linear", T).astype(np.float64)
    alphas = 1.0 - betas
    alphacums = np.cumprod(alphas, axis=0)

    # 2) DDIM timesteps
    for method in ["uniform", "quad"]:
        tt = torch_make_ddim_timesteps(method, S, T, verbose=False)
        tj = jt_make_ddim_timesteps(method, S, T, verbose=False)
        d = max_abs(tt, tj)
        same = bool(np.array_equal(np.asarray(tt), np.asarray(tj)))
        print(f"[ddim_timesteps] method={method:7s} same={same} max_abs={d:.6e}")

    # 3) DDIM sampling params (sigmas/alphas/alphas_prev)
    tt = torch_make_ddim_timesteps("uniform", S, T, verbose=False)
    sig_t, a_t, ap_t = torch_make_ddim_sampling_parameters(alphacums, tt, eta=0.0, verbose=False)
    sig_j, a_j, ap_j = jt_make_ddim_sampling_parameters(alphacums, tt, eta=0.0, verbose=False)
    print(f"[ddim_params] sigmas   max_abs={max_abs(sig_t, sig_j):.6e}")
    print(f"[ddim_params] alphas   max_abs={max_abs(a_t, a_j):.6e}")
    print(f"[ddim_params] a_prev   max_abs={max_abs(ap_t, ap_j):.6e}")

    # 4) timestep_embedding
    t_idx = rng.randint(0, T, size=(8,), dtype=np.int64)
    t_torch = torch.from_numpy(t_idx)
    emb_t = torch_timestep_embedding(t_torch, 320, repeat_only=False).detach().cpu().numpy()
    emb_j = jt_timestep_embedding(jt.array(t_idx), 320, repeat_only=False).numpy()
    print(f"[timestep_embedding] max_abs={max_abs(emb_t, emb_j):.6e}")

    # 5) extract_into_tensor
    a = rng.randn(T).astype(np.float32)
    t_idx2 = rng.randint(0, T, size=(4,), dtype=np.int64)
    x_shape = (4, 3, 16, 16)
    out_t = torch_extract_into_tensor(torch.from_numpy(a), torch.from_numpy(t_idx2), x_shape).detach().cpu().numpy()
    out_j = jt_extract_into_tensor(a, t_idx2, x_shape).numpy()
    print(f"[extract_into_tensor] out_shape_torch={tuple(out_t.shape)} out_shape_jt={tuple(out_j.shape)}")
    print(f"[extract_into_tensor] max_abs={max_abs(out_t, out_j):.6e}")


if __name__ == "__main__":
    main()
