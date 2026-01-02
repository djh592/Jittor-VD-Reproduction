import jittor as jt
from jittor import nn
import numpy as np
import numpy.random as npr
from contextlib import contextmanager

from lib.model_zoo.common.jt_get_model import get_model, register
from lib.log_service import print_log

symbol = 'vd'

from .jt_diffusion_utils import extract_into_tensor, make_beta_schedule, timestep_embedding
from .jt_ema import LitEma


def highlight_print(info):
    print_log('')
    print_log(''.join(['#'] * (len(info) + 4)))
    print_log('# ' + info + ' #')
    print_log(''.join(['#'] * (len(info) + 4)))
    print_log('')


class _ModuleDict(nn.Module):
    def __init__(self):
        super().__init__()
        self._k2attr = {}
        self._keys = []

    def _sanitize(self, k: str) -> str:
        s = k.replace('.', '_')
        if len(s) == 0:
            s = "empty_key"
        base = s
        i = 0
        while hasattr(self, s):
            i += 1
            s = f"{base}_{i}"
        return s

    def __setitem__(self, key: str, module):
        attr = self._sanitize(key)
        self._k2attr[key] = attr
        self._keys.append(key)
        setattr(self, attr, module)

    def __getitem__(self, key: str):
        return getattr(self, self._k2attr[key])

    def keys(self):
        return list(self._keys)

    def items(self):
        for k in self._keys:
            yield k, self[k]

    def values(self):
        for k in self._keys:
            yield self[k]

    def __iter__(self):
        return iter(self._keys)


class String_Reg_Buffer(nn.Module):
    def __init__(self, output_string: str):
        super().__init__()
        b = list(bytes(output_string, "utf8"))
        self.output_string = jt.array(b, dtype=jt.uint8).stop_grad()

    def execute(self, *args, **kwargs):
        list_str = self.output_string.numpy().tolist()
        s = bytes(list_str).decode("utf8")
        return s


@register('vd_v2_0')
class VD_v2_0(nn.Module):
    def __init__(self,
                 vae_cfg_list,
                 ctx_cfg_list,
                 diffuser_cfg_list,
                 global_layer_ptr=None,

                 parameterization="eps",
                 timesteps=1000,
                 use_ema=False,

                 beta_schedule="linear",
                 beta_linear_start=1e-4,
                 beta_linear_end=2e-2,
                 given_betas=None,
                 cosine_s=8e-3,

                 loss_type="l2",
                 l_simple_weight=1.,
                 l_elbo_weight=0.,

                 v_posterior=0.,
                 learn_logvar=False,
                 logvar_init=0,

                 latent_scale_factor=None):
        super().__init__()
        assert parameterization in ["eps", "x0"], 'currently only supporting "eps" and "x0"'
        self.parameterization = parameterization
        highlight_print(f"Running in {self.parameterization} mode")

        self._buffers = {}

        self.vae = self.get_model_list(vae_cfg_list)
        self.ctx = self.get_model_list(ctx_cfg_list)
        self.diffuser = self.get_model_list(diffuser_cfg_list)
        self.global_layer_ptr = global_layer_ptr

        assert self.check_diffuser(), "diffuser layers are not aligned!"

        self.use_ema = use_ema
        if self.use_ema:
            self.model_ema = LitEma(self)
            print_log(f"Keeping EMAs of {len(list(self.buffers()))} buffers.")

        self.loss_type = loss_type
        self.l_simple_weight = l_simple_weight
        self.l_elbo_weight = l_elbo_weight
        self.v_posterior = v_posterior

        self.device = 'cpu'

        self.register_schedule(
            given_betas=given_betas,
            beta_schedule=beta_schedule,
            timesteps=timesteps,
            linear_start=beta_linear_start,
            linear_end=beta_linear_end,
            cosine_s=cosine_s
        )

        self.learn_logvar = learn_logvar
        logvar = jt.full([self.num_timesteps], float(logvar_init), dtype=jt.float32).stop_grad()
        if self.learn_logvar:
            # 让它变成可训练参数
            logvar = nn.Parameter(logvar)
        self.logvar = logvar

        self.latent_scale_factor = {} if latent_scale_factor is None else latent_scale_factor

        # parameter_group: 你后续 optimizer 侧会用到
        self.parameter_group = {}
        for namei, diffuseri in self.diffuser.items():
            # 假设 diffuseri.parameter_group 结构保持不变
            for pgni, pgi in diffuseri.parameter_group.items():
                self.parameter_group[f"diffuser_{namei}_{pgni}"] = pgi

    # ----------------------------
    # register_buffer 替代实现
    # ----------------------------
    def register_buffer(self, name: str, var: jt.Var, persistent: bool = True):
        """
        用 stop_grad() 的 Var 作为 buffer（不参与梯度），并记录在 self._buffers 里。
        persistent 这里先保留字段位（和 torch 对齐），你若要保存/加载时区分，再扩展。
        """
        if isinstance(var, jt.Var):
            var = var.stop_grad()
        self._buffers[name] = {"var": var, "persistent": persistent}
        setattr(self, name, var)

    def buffers(self):
        for k in self._buffers:
            yield self._buffers[k]["var"]

    def named_buffers(self):
        for k in self._buffers:
            yield k, self._buffers[k]["var"]

    def to(self, device: str):
        self.device = device
        if isinstance(device, str) and device.startswith("cuda"):
            jt.flags.use_cuda = 1
        else:
            jt.flags.use_cuda = 0
        return self

    def get_model_list(self, cfg_list):
        net = _ModuleDict()
        for name, cfg in cfg_list:
            if not isinstance(cfg, str):
                net[name] = get_model()(cfg)
            else:
                net[name] = String_Reg_Buffer(cfg)
        return net

    def register_schedule(self,
                          given_betas=None,
                          beta_schedule="linear",
                          timesteps=1000,
                          linear_start=1e-4,
                          linear_end=2e-2,
                          cosine_s=8e-3):
        if given_betas is not None:
            betas = given_betas
        else:
            betas = make_beta_schedule(
                beta_schedule, timesteps,
                linear_start=linear_start,
                linear_end=linear_end,
                cosine_s=cosine_s
            )

        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps_, = betas.shape
        self.num_timesteps = int(timesteps_)
        self.linear_start = linear_start
        self.linear_end = linear_end
        assert alphas_cumprod.shape[0] == self.num_timesteps, "alphas have to be defined for each timestep"

        to_jt = lambda x: jt.array(x, dtype=jt.float32).stop_grad()

        self.register_buffer('betas', to_jt(betas))
        self.register_buffer('alphas_cumprod', to_jt(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_jt(alphas_cumprod_prev))

        self.register_buffer('sqrt_alphas_cumprod', to_jt(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_jt(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod', to_jt(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_jt(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_jt(np.sqrt(1. / alphas_cumprod - 1)))

        posterior_variance = (1 - self.v_posterior) * betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod) + self.v_posterior * betas
        self.register_buffer('posterior_variance', to_jt(posterior_variance))
        self.register_buffer('posterior_log_variance_clipped', to_jt(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_jt(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_jt((1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

        if self.parameterization == "eps":
            lvlb_weights = (betas ** 2) / (2.0 * posterior_variance * alphas * (1.0 - alphas_cumprod))
        elif self.parameterization == "x0":
            lvlb_weights = 0.5 * np.sqrt(alphas_cumprod) / (2.0 * 1.0 - alphas_cumprod)
        else:
            raise NotImplementedError("mu not supported")

        if lvlb_weights.shape[0] >= 2:
            lvlb_weights[0] = lvlb_weights[1]
        self.register_buffer('lvlb_weights', to_jt(lvlb_weights), persistent=False)

        assert not np.isnan(lvlb_weights).all()

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.parameters())
            self.model_ema.copy_to(self)
            if context is not None:
                print_log(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.parameters())
                if context is not None:
                    print_log(f"{context}: Restored training weights")

    # ----------------------------
    # diffusion core
    # ----------------------------
    def q_mean_variance(self, x_start, t):
        mean = extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        variance = extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = extract_into_tensor(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance

    def predict_start_from_noise(self, x_t, t, noise):
        v1 = extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        v2 = extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return v1 * x_t - v2 * noise

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = jt.randn(x_start.shape).cast(x_start.dtype)
        return (extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def get_loss(self, pred, target, mean=True):
        if self.loss_type == 'l1':
            loss = jt.abs(target - pred)
            if mean:
                loss = loss.mean()
            return loss
        elif self.loss_type == 'l2':
            loss = (target - pred) * (target - pred)
            if mean:
                loss = loss.mean()
            return loss
        else:
            raise NotImplementedError(f"unknown loss type '{self.loss_type}'")

    # ----------------------------
    # forward/execute
    # ----------------------------
    def execute(self, x_info, c_info):
        x = x_info['x']
        # jt.randint(low, high, shape)
        t = jt.randint(0, self.num_timesteps, [x.shape[0]], dtype=jt.int32)
        return self.p_losses(x_info, t, c_info)

    def p_losses(self, x_info, t, c_info, noise=None):
        x = x_info['x']
        if noise is None:
            noise = jt.randn(x.shape).cast(x.dtype)

        x_noisy = self.q_sample(x_start=x, t=t, noise=noise)
        x_info = dict(x_info)
        x_info['x'] = x_noisy

        model_output = self.apply_model(x_info, t, c_info)

        if self.parameterization == "x0":
            target = x
        elif self.parameterization == "eps":
            target = noise
        else:
            raise NotImplementedError()

        bs = model_output.shape[0]
        loss_simple = self.get_loss(model_output, target, mean=False).reshape([bs, -1]).mean(-1)

        loss_dict = {}
        loss_dict['loss_simple'] = loss_simple.mean()

        # logvar[t]
        logvar_t = self.logvar[t]
        loss = loss_simple / jt.exp(logvar_t) + logvar_t

        if self.learn_logvar:
            loss_dict['loss_gamma'] = loss.mean()
            loss_dict['logvar'] = self.logvar.mean()

        loss = self.l_simple_weight * loss.mean()

        loss_vlb = self.get_loss(model_output, target, mean=False).reshape([bs, -1]).mean(-1)
        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict['loss_vlb'] = loss_vlb
        loss_dict['Loss'] = loss

        return loss, loss_dict

    # ----------------------------
    # encode/decode helpers
    # ----------------------------
    def vae_encode(self, x, which, **kwargs):
        with jt.no_grad():
            z = self.vae[which].encode(x, **kwargs)
            if self.latent_scale_factor is not None and self.latent_scale_factor.get(which, None) is not None:
                return self.latent_scale_factor[which] * z
            return z

    def vae_decode(self, z, which, **kwargs):
        with jt.no_grad():
            if self.latent_scale_factor is not None and self.latent_scale_factor.get(which, None) is not None:
                scale = self.latent_scale_factor[which]
                z = (1.0 / scale) * z
            x = self.vae[which].decode(z, **kwargs)
            return x

    def ctx_encode(self, x, which, **kwargs):
        with jt.no_grad():
            if which.startswith('vae_'):
                return self.vae[which[4:]].encode(x, **kwargs)
            return self.ctx[which].encode(x, **kwargs)

    def ctx_encode_trainable(self, x, which, **kwargs):
        if which.startswith('vae_'):
            return self.vae[which[4:]].encode(x, **kwargs)
        return self.ctx[which].encode(x, **kwargs)

    def check_diffuser(self):
        order = None
        for idx, (_, diffuseri) in enumerate(self.diffuser.items()):
            if idx == 0:
                order = diffuseri.layer_order
            else:
                if order != diffuseri.layer_order:
                    return False
        return True

    def on_train_batch_start(self, x):
        pass

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.model_ema(self)

    # ----------------------------
    # apply_model
    # ----------------------------
    def apply_model(self, x_info, timesteps, c_info):
        x_type, x = x_info['type'], x_info['x']
        c_type, c = c_info['type'], c_info['c']
        dtype = x.dtype

        hs = []

        glayer_ptr = x_type if self.global_layer_ptr is None else self.global_layer_ptr
        model_channels = self.diffuser[glayer_ptr].model_channels

        t_emb = timestep_embedding(timesteps, model_channels, repeat_only=False).cast(dtype)
        emb = self.diffuser[glayer_ptr].time_embed(t_emb)

        d_iter = iter(self.diffuser[x_type].data_blocks)
        c_iter = iter(self.diffuser[c_type].context_blocks)

        i_order = self.diffuser[x_type].i_order
        m_order = self.diffuser[x_type].m_order
        o_order = self.diffuser[x_type].o_order

        h = x
        for ltype in i_order:
            if ltype == 'd':
                module = next(d_iter)
                h = module(h, emb, None)
            elif ltype == 'c':
                module = next(c_iter)
                h = module(h, emb, c)
            elif ltype == 'save_hidden_feature':
                hs.append(h)

        for ltype in m_order:
            if ltype == 'd':
                module = next(d_iter)
                h = module(h, emb, None)
            elif ltype == 'c':
                module = next(c_iter)
                h = module(h, emb, c)

        for ltype in o_order:
            if ltype == 'load_hidden_feature':
                h = jt.concat([h, hs.pop()], dim=1)
            elif ltype == 'd':
                module = next(d_iter)
                h = module(h, emb, None)
            elif ltype == 'c':
                module = next(c_iter)
                h = module(h, emb, c)

        return h

    def context_mixing(self, x, emb, context_module_list, context_info_list, mixing_type):
        nm = len(context_module_list)
        nc = len(context_info_list)
        assert nm == nc

        context = [c_info['c'] for c_info in context_info_list]
        cratio = np.array([c_info['ratio'] for c_info in context_info_list], dtype=np.float64)
        cratio = cratio / cratio.sum()

        if mixing_type == 'attention':
            h = None
            for module, c, r in zip(context_module_list, context, cratio):
                hi = module(x, emb, c) * float(r)
                h = hi if h is None else (h + hi)
            return h
        elif mixing_type == 'layer':
            ni = npr.choice(nm, p=cratio)
            module = context_module_list[ni]
            c = context[ni]
            return module(x, emb, c)
        else:
            raise ValueError(f"Unknown mixing_type={mixing_type}")

    def apply_model_multicontext(self, x_info, timesteps, c_info_list, mixing_type='attention'):
        """
        c_info_list: [{'type':..., 'c':..., 'ratio':...}, ...]
        """
        x_type, x = x_info['type'], x_info['x']
        dtype = x.dtype

        hs = []

        model_channels = self.diffuser[x_type].model_channels
        t_emb = timestep_embedding(timesteps, model_channels, repeat_only=False).cast(dtype)
        emb = self.diffuser[x_type].time_embed(t_emb)

        d_iter = iter(self.diffuser[x_type].data_blocks)
        c_iter_list = [iter(self.diffuser[c_info['type']].context_blocks) for c_info in c_info_list]

        i_order = self.diffuser[x_type].i_order
        m_order = self.diffuser[x_type].m_order
        o_order = self.diffuser[x_type].o_order

        h = x
        for ltype in i_order:
            if ltype == 'd':
                module = next(d_iter)
                h = module(h, emb, None)
            elif ltype == 'c':
                module_list = [next(c_iteri) for c_iteri in c_iter_list]
                h = self.context_mixing(h, emb, module_list, c_info_list, mixing_type)
            elif ltype == 'save_hidden_feature':
                hs.append(h)

        for ltype in m_order:
            if ltype == 'd':
                module = next(d_iter)
                h = module(h, emb, None)
            elif ltype == 'c':
                module_list = [next(c_iteri) for c_iteri in c_iter_list]
                h = self.context_mixing(h, emb, module_list, c_info_list, mixing_type)

        for ltype in o_order:
            if ltype == 'load_hidden_feature':
                h = jt.concat([h, hs.pop()], dim=1)
            elif ltype == 'd':
                module = next(d_iter)
                h = module(h, emb, None)
            elif ltype == 'c':
                module_list = [next(c_iteri) for c_iteri in c_iter_list]
                h = self.context_mixing(h, emb, module_list, c_info_list, mixing_type)

        return h
