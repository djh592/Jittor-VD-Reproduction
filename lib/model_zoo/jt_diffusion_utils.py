import os
import math
import numpy as np

import jittor as jt
import jittor.nn as nn

def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == "linear":
        betas = (np.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=np.float64) ** 2)
    elif schedule == "cosine":
        timesteps = (np.arange(n_timestep + 1, dtype=np.float64) / n_timestep + cosine_s)
        alphas = timesteps / (1 + cosine_s) * np.pi / 2
        alphas = np.cos(alphas) ** 2
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = np.clip(betas, a_min=0, a_max=0.999)
    elif schedule == "sqrt_linear":
        betas = np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)
    elif schedule == "sqrt":
        betas = np.sqrt(np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64))
    else:
        raise ValueError(f"schedule '{schedule}' unknown.")
    return betas

def make_ddim_timesteps(ddim_discr_method, num_ddim_timesteps, num_ddpm_timesteps, verbose=True):
    if ddim_discr_method == "uniform":
        c = num_ddpm_timesteps // num_ddim_timesteps
        ddim_timesteps = np.asarray(list(range(0, num_ddpm_timesteps, c)))
    elif ddim_discr_method == "quad":
        ddim_timesteps = (np.linspace(0, np.sqrt(num_ddpm_timesteps * .8), num_ddim_timesteps) ** 2).astype(int)
    else:
        raise NotImplementedError(f"There is no ddim discretization method  called '{ddim_discr_method}'")

    steps_out = ddim_timesteps + 1
    if verbose:
        print(f"Selected timesteps for ddim sampler: {steps_out}")
    return steps_out

def make_ddim_sampling_parameters(alphacums, ddim_timesteps, eta, verbose=True):
    alphas = alphacums[ddim_timesteps]
    alphas_prev = np.asarray([alphacums[0]] + alphacums[ddim_timesteps[:-1]].tolist())

    sigmas = eta * np.sqrt((1 - alphas_prev) / (1 - alphas) * (1 - alphas / alphas_prev))
    if verbose:
        print(f"Selected alphas for ddim sampler: a_t: {alphas}; a_(t-1): {alphas_prev}")
        print(f"For the chosen value of eta, which is {eta}, "
              f"this results in the following sigma_t schedule for ddim sampler {sigmas}")
    return sigmas, alphas, alphas_prev

def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)

def extract_into_tensor(a, t, x_shape):
    """Match the PyTorch helper: gather 1-D array `a` at indices `t` and reshape to broadcastable tensor.

    Args:
        a: 1-D schedule array/Var with length T
        t: indices Var/ndarray with shape [b] or [b, ...]
        x_shape: target tensor shape (usually x_start.shape)
    Returns:
        Var with shape [b, 1, 1, ...] (same ndims as x_shape)
    """
    if not isinstance(a, jt.Var):
        a = jt.array(a)
    if isinstance(t, np.ndarray):
        t = jt.array(t)
    if not isinstance(t, jt.Var):
        t = jt.array(t)

    # Flatten t to [b]
    t = t.reshape([-1]).int64()
    b = int(t.shape[0])

    # Advanced indexing works for 1-D schedules.
    out = a[t]
    # Reshape to [b, 1, 1, ...] to broadcast over x_shape.
    return out.reshape([b] + [1] * (len(x_shape) - 1))

class CheckpointFunction(jt.Function):
    def execute(self, run_function, length, *args):
        self.run_function = run_function
        self.length = int(length)
        self.input_vars = list(args[:self.length])
        self.param_vars = list(args[self.length:])

        with jt.no_grad():
            output_vars = self.run_function(*self.input_vars)
        return output_vars

    def grad(self, *output_grads):
        self.input_vars = [v.detach() for v in self.input_vars]
        for v in self.input_vars:
            v.start_grad()

        with jt.enable_grad():
            shallow_copies = [v.clone() for v in self.param_vars]
            output_vars = self.run_function(*shallow_copies)
            if not isinstance(output_vars, (tuple, list)):
                output_vars = (output_vars,)
            if not isinstance(output_grads, (tuple, list)):
                output_grads = (output_grads,)
            
            vjp = None
            for o, g in zip(output_vars, output_grads):
                if g is None:
                    continue
                term = (o * g).sum()
                vjp = term if vjp is None else (vjp + term)
        
        input_grads = jt.grad(vjp, self.input_vars + self.param_vars)
        return (None, None) + input_grads
    
def checkpoint(func, inputs, params, flag):
    if flag:
        args = tuple(inputs) + tuple(params)
        return CheckpointFunction.apply(func, len(inputs), *args)
    else:
        return func(*inputs)
    
def timestep_embedding(timesteps, dim, max_period=10000, repeat_only=False):
    if isinstance(timesteps, np.ndarray):
        timesteps = jt.array(timesteps)
    
    if not repeat_only:
        half = dim // 2
        freqs = jt.arange(0, half).float32() / float(half)
        freqs = jt.exp((-math.log(max_period)) * freqs)
        args = timesteps.float32().reshape((-1, 1)) * freqs.reshape((1, -1))
        embedding = jt.concat([jt.cos(args), jt.sin(args)], dim=-1)
        if dim % 2 == 1:
            embedding = jt.concat([embedding, jt.zeros([embedding.shape[0], 1], dtype=embedding.dtype)], dim=-1)
    else:
        embedding = timesteps.reshape((-1, 1))
        embedding = embedding.broadcast((embedding.shape[0], dim), (1,))
    return embedding

def noise_like(v, repeat=False):
    noise = jt.randn_like(v)
    if repeat:
        bs = v.shape[0]
        noise = noise[0:1].broadcast((bs,) + tuple(v.shape[1:]), [0])
    return noise
