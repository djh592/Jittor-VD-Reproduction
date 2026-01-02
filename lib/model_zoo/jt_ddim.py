import numpy as np
from tqdm import tqdm
import jittor as jt
import os
import time

from .jt_diffusion_utils import make_ddim_sampling_parameters, make_ddim_timesteps, noise_like

class DDIMSampler(object):
    def __init__(self, model, schedule="linear", **kwargs):
        super().__init__()
        self.model = model
        self.ddpm_num_timesteps = model.num_timesteps
        self.schedule = schedule

    @staticmethod
    def _to_jittor(x, dtype="float32"):
        if isinstance(x, jt.Var):
            v = x.astype(dtype)
        else:
            v = jt.array(x, dtype=dtype)
        if jt.flags.use_cuda:
            v = v.cuda()
        return v

    def register_buffer(self, name, attr):
        if isinstance(attr, jt.Var):
            attr = attr.stop_grad()
        setattr(self, name, attr)

    def make_schedule(self, ddim_num_steps, ddim_discretize="uniform", ddim_eta=0., verbose=True):
        self.ddim_timesteps = make_ddim_timesteps(ddim_discr_method=ddim_discretize, 
                                                  num_ddim_timesteps=ddim_num_steps,
                                                  num_ddpm_timesteps=self.ddpm_num_timesteps,
                                                  verbose=verbose)
        betas = self.model.betas
        assert betas.shape[0] == self.ddpm_num_timesteps, 'betas have to be defined for each timestep'
        alphas_cumprod = self.model.alphas_cumprod
        assert alphas_cumprod.shape[0] == self.ddpm_num_timesteps, 'alphas have to be defined for each timestep'
        alphas_cumprod_prev = self.model.alphas_cumprod_prev
        assert alphas_cumprod_prev.shape[0] == self.ddpm_num_timesteps, 'alphas_cumprod_prev have to be defined for each timestep'

        self.register_buffer('betas', self._to_jittor(betas))
        self.register_buffer('alphas_cumprod', self._to_jittor(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', self._to_jittor(alphas_cumprod_prev))

        self.register_buffer('sqrt_alphas_cumprod', jt.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', jt.sqrt(1. - self.alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', jt.log(1. - self.alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', jt.sqrt(1. / self.alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', jt.sqrt(1. / self.alphas_cumprod - 1))
        
        ddim_sigms, ddim_alphas, ddim_alphas_prev = make_ddim_sampling_parameters(
            alphacums=self.alphas_cumprod.numpy(),
            ddim_timesteps=self.ddim_timesteps,
            eta=ddim_eta,
            verbose=verbose
        )

        self.register_buffer('ddim_sigmas', self._to_jittor(ddim_sigms))
        self.register_buffer('ddim_alphas', self._to_jittor(ddim_alphas))
        self.register_buffer('ddim_alphas_prev', self._to_jittor(ddim_alphas_prev))
        self.register_buffer('ddim_sqrt_one_minus_alphas', jt.sqrt(1. - self.ddim_alphas))
        sigmas_for_original_sampling_steps = ddim_eta * jt.sqrt(
            (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod) * (
                        1 - self.alphas_cumprod / self.alphas_cumprod_prev))
        self.register_buffer('ddim_sigmas_for_original_num_steps', sigmas_for_original_sampling_steps)
            
    @jt.no_grad()
    def sample(self, steps, shape, x_info, c_info, eta=0., temperature=1., noise_dropout=0., verbose=True, log_every_t=100):
        self.make_schedule(ddim_num_steps=steps, ddim_eta=eta, verbose=verbose)
        print(f"Data shape for DDIM sampling is {shape}, eta {eta}")
        samples, intermediates = self.ddim_sampling(
            shape,
            x_info=x_info,
            c_info=c_info,
            noise_dropout=noise_dropout,
            temperature=temperature,
            log_every_t=log_every_t,)
        return samples, intermediates
    
    @jt.no_grad()
    def ddim_sampling(self, shape, x_info, c_info, noise_dropout=0., temperature=1., log_every_t=100):
        debug_timing = os.environ.get("JT_DDIM_DEBUG", "0") in ("1", "true", "True")
        sync_each_step = os.environ.get("JT_DDIM_SYNC", "0") in ("1", "true", "True")
        dump_stats = os.environ.get("JT_DDIM_STATS", "0") in ("1", "true", "True")
        dtype = str(c_info['conditioning'].dtype)
        bs = shape[0]
        timesteps = self.ddim_timesteps

        if ('xt' in x_info) and (x_info['xt'] is not None):
            xt = self._to_jittor(x_info['xt'], dtype=dtype)
            x_info['x'] = xt
        elif ('x0' in x_info) and (x_info['x0'] is not None):
            x0 = self._to_jittor(x_info['x0'], dtype=dtype)
            # x0_forward_timesteps is conceptually in [0, steps]. Some callers
            # (including the original app.py logic) may pass exactly `steps`.
            # Our internal indexing requires a valid index into `timesteps`.
            x0_forward = int(x_info['x0_forward_timesteps'])
            if x0_forward <= 0:
                x_info['x'] = x0
            else:
                x0_forward = min(x0_forward, int(timesteps.shape[0]) - 1)
                t_scalar = int(timesteps[x0_forward])
                ts = jt.full((bs,), t_scalar, dtype="int64")
                timesteps = timesteps[:x0_forward]
                x0_nz = self.model.q_sample(x0, ts)
                x_info['x'] = x0_nz
        else:
            x_info['x'] = jt.randn(shape, dtype=dtype)

        intermediates = {'pred_xt': [], 'pred_x0': []}
        time_range = np.flip(timesteps)
        total_steps = timesteps.shape[0]

        iterator = tqdm(time_range, desc='DDIM Sampler', total=total_steps)
        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = jt.full((bs,), step, dtype="int64")

            if debug_timing:
                t0 = time.time()

            outs = self.p_sample_ddim(
                x_info, c_info, ts, index, 
                noise_dropout=noise_dropout,
                temperature=temperature,)
            pred_xt, pred_x0 = outs

            if dump_stats:
                # Print a lightweight stat summary for sample 0.
                try:
                    xt0 = pred_xt[0].float32()
                    x00 = pred_x0[0].float32()
                    # Reduce to scalars on host; sync is implicit when calling .numpy().
                    xt0n = xt0.numpy()
                    x00n = x00.numpy()
                    if (i == 0) or (i == total_steps - 1) or (index % 10 == 0):
                        print(
                            f"[ddim] i={i+1}/{total_steps} step={int(step)} index={index} "
                            f"xt(mean={float(xt0n.mean()):.6f},std={float(xt0n.std()):.6f},min={float(xt0n.min()):.6f},max={float(xt0n.max()):.6f}) "
                            f"x0(mean={float(x00n.mean()):.6f},std={float(x00n.std()):.6f},min={float(x00n.min()):.6f},max={float(x00n.max()):.6f})"
                        )
                except Exception:
                    pass

            if sync_each_step:
                # Force execution so tqdm reflects real compute time.
                try:
                    pred_xt.sync()
                except Exception:
                    try:
                        jt.sync_all()
                    except Exception:
                        pass

            if debug_timing:
                dt = time.time() - t0
                print(f"[DDIM] i={i+1}/{total_steps} index={index} step={int(step)} dt={dt:.3f}s")
            x_info['x'] = pred_xt

            if index % log_every_t == 0 or index == total_steps - 1:
                intermediates['pred_xt'].append(pred_xt)
                intermediates['pred_x0'].append(pred_x0)

        return pred_xt, intermediates

    @jt.no_grad()
    def p_sample_ddim(self, x_info, c_info, t, index, repeat_noise=False, use_original_steps=False, noise_dropout=0., temperature=1.):
        x = x_info['x']
        b = x.shape[0]
        unconditional_guidance_scale = c_info['unconditional_guidance_scale']
        dump_cfg_stats = os.environ.get("JT_CFG_STATS", "0") in ("1", "true", "True")
        
        if unconditional_guidance_scale == 1.:
            c_info['c'] = c_info['conditioning']
            e_t = self.model.apply_model(x_info, t, c_info)
        else:
            x_in = jt.concat([x] * 2)
            t_in = jt.concat([t] * 2)
            c_in = jt.concat([c_info['unconditional_conditioning'], c_info['conditioning']])
            x_info['x'] = x_in
            c_info['c'] = c_in
            e_t_uncond, e_t_cond = self.model.apply_model(x_info, t_in, c_info).chunk(2)
            if dump_cfg_stats and (index == 0 or index % 10 == 0):
                try:
                    u0 = e_t_uncond[0].float32().numpy()
                    c0 = e_t_cond[0].float32().numpy()
                    d0 = (e_t_cond[0] - e_t_uncond[0]).float32().numpy()
                    print(
                        f"[cfg] index={int(index)} t={int(t[0])} scale={float(unconditional_guidance_scale)} "
                        f"eps_u(mean={float(u0.mean()):.6f},std={float(u0.std()):.6f}) "
                        f"eps_c(mean={float(c0.mean()):.6f},std={float(c0.std()):.6f}) "
                        f"delta(mean={float(d0.mean()):.6f},std={float(d0.std()):.6f})"
                    )
                except Exception:
                    pass
            e_t = e_t_uncond + unconditional_guidance_scale * (e_t_cond - e_t_uncond)

        alphas = self.model.alphas_cumprod if use_original_steps else self.ddim_alphas
        alphas_prev = self.model.alphas_cumprod_prev if use_original_steps else self.ddim_alphas_prev
        sqrt_one_minus_alphas = self.model.sqrt_one_minus_alphas_cumprod if use_original_steps else self.ddim_sqrt_one_minus_alphas
        sigmas = self.model.ddim_sigmas_for_original_num_steps if use_original_steps else self.ddim_sigmas

        extended_shape = [b] + [1] * (len(e_t.shape) - 1)
        ones = jt.ones(extended_shape, dtype=x.dtype)
        a_t = ones * alphas[index]
        a_prev = ones * alphas_prev[index]
        sigma_t = ones * sigmas[index]
        sqrt_one_minus_at = ones * sqrt_one_minus_alphas[index]

        # current prediction for x_0
        pred_x0 = (x - sqrt_one_minus_at * e_t) / a_t.sqrt()
        dir_xt = (1. - a_prev - sigma_t**2).sqrt() * e_t
        noise = sigma_t * noise_like(x, repeat_noise) * temperature
        if noise_dropout > 0.:
            noise = jt.nn.dropout(noise, p=noise_dropout)
        x_prev = a_prev.sqrt() * pred_x0 + dir_xt + noise
        return x_prev, pred_x0
    
    @jt.no_grad()
    def sample_multicontext(self, steps, shape, x_info, c_info_list, eta=0., temperature=1., noise_dropout=0., verbose=True, log_every_t=100):
        self.make_schedule(ddim_num_steps=steps, ddim_eta=eta, verbose=verbose)
        print(f"Data shape for DDIM sampling is {shape}, eta {eta}")
        samples, intermediates = self.ddim_sampling_multicontext(
            shape,
            x_info=x_info,
            c_info_list=c_info_list,
            noise_dropout=noise_dropout,
            temperature=temperature,
            log_every_t=log_every_t)
        return samples, intermediates

    @jt.no_grad()
    def ddim_sampling_multicontext(self, shape, x_info, c_info_list, noise_dropout=0., temperature=1., log_every_t=100):
        dtype = str(c_info_list[0]['conditioning'].dtype)
        bs = shape[0]
        timesteps = self.ddim_timesteps

        if ('xt' in x_info) and (x_info['xt'] is not None):
            xt = self._to_jittor(x_info['xt'], dtype=dtype)
            x_info['x'] = xt
        elif ('x0' in x_info) and (x_info['x0'] is not None):
            x0 = self._to_jittor(x_info['x0'], dtype=dtype)
            t_scalar = int(timesteps[x_info['x0_forward_timesteps']])
            ts = jt.full((bs,), t_scalar, dtype="int64")
            timesteps = timesteps[:x_info['x0_forward_timesteps']]
            x0_nz = self.model.q_sample(x0, ts)
            x_info['x'] = x0_nz
        else:
            x_info['x'] = jt.randn(shape, dtype=dtype)

        intermediates = {'pred_xt': [], 'pred_x0': []}
        time_range = np.flip(timesteps)
        total_steps = timesteps.shape[0]

        iterator = tqdm(time_range, desc='DDIM Sampler', total=total_steps)
        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = jt.full((bs,), step, dtype="int64")

            outs = self.p_sample_ddim_multicontext(
                x_info, c_info_list, ts, index, 
                noise_dropout=noise_dropout,
                temperature=temperature,)
            pred_xt, pred_x0 = outs
            x_info['x'] = pred_xt

            if index % log_every_t == 0 or index == total_steps - 1:
                intermediates['pred_xt'].append(pred_xt)
                intermediates['pred_x0'].append(pred_x0)
        
        return pred_xt, intermediates
    
    @jt.no_grad()
    def p_sample_ddim_multicontext(self, x_info, c_info_list, t, index, repeat_noise=False, use_original_steps=False, noise_dropout=0., temperature=1.):
        x = x_info['x']
        b = x.shape[0]
        unconditional_guidance_scale = c_info_list[0]['unconditional_guidance_scale']

        for c_info in c_info_list:
            if unconditional_guidance_scale is None:
                unconditional_guidance_scale = c_info['unconditional_guidance_scale']
            else:
                assert unconditional_guidance_scale==c_info['unconditional_guidance_scale'], \
                    "A different unconditional guidance scale between different context is not allowed!"
            if unconditional_guidance_scale == 1.:
                c_info['c'] = c_info['conditioning']
            else:
                c_in = jt.concat([c_info['unconditional_conditioning'], c_info['conditioning']])
                c_info['c'] = c_in

        if unconditional_guidance_scale == 1.:
            e_t = self.model.apply_model_multicontext(x_info, t, c_info_list)
        else:
            x_in = jt.concat([x] * 2)
            t_in = jt.concat([t] * 2)
            x_info['x'] = x_in
            e_t_uncond, e_t = self.model.apply_model_multicontext(x_info, t_in, c_info_list).chunk(2)
            e_t = e_t_uncond + unconditional_guidance_scale * (e_t - e_t_uncond)

        alphas = self.model.alphas_cumprod if use_original_steps else self.ddim_alphas
        alphas_prev = self.model.alphas_cumprod_prev if use_original_steps else self.ddim_alphas_prev
        sqrt_one_minus_alphas = self.model.sqrt_one_minus_alphas_cumprod if use_original_steps else self.ddim_sqrt_one_minus_alphas
        sigmas = self.model.ddim_sigmas_for_original_num_steps if use_original_steps else self.ddim_sigmas

        extended_shape = [b] + [1] * (len(e_t.shape) - 1)
        ones = jt.ones(extended_shape, dtype=x.dtype)
        a_t = ones * alphas[index]
        a_prev = ones * alphas_prev[index]
        sigma_t = ones * sigmas[index]
        sqrt_one_minus_at = ones * sqrt_one_minus_alphas[index]

        pred_x0 = (x - sqrt_one_minus_at * e_t) / a_t.sqrt()
        dir_xt = (1. - a_prev - sigma_t**2).sqrt() * e_t
        noise = sigma_t * noise_like(x, repeat_noise) * temperature
        if noise_dropout > 0.:
            noise = jt.nn.dropout(noise, p=noise_dropout)
        x_prev = a_prev.sqrt() * pred_x0 + dir_xt + noise
        return x_prev, pred_x0