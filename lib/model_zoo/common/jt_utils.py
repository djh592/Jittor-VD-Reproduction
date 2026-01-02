import copy
import functools
import itertools
import numpy as np

import jittor as jt
from jittor import nn, init


########
# unit #
########

def singleton(class_):
    instances = {}
    def getinstance(*args, **kwargs):
        if class_ not in instances:
            instances[class_] = class_(*args, **kwargs)
        return instances[class_]
    return getinstance

def register(name):
    def wrapper(class_):
        get_unit().register(name, class_)
        return class_
    return wrapper

def str2value(v: str) -> object:
    v = v.strip()
    try:
        return int(v)
    except:
        pass
    try:
        return float(v)
    except:
        pass
    if v in ('True', 'true'):
        return True
    elif v in ('False', 'false'):
        return False
    else:
        return v
    
@singleton
class get_unit(object):
    def __init__(self):
        self.unit = {}
        self.register('none', None)

        # general convolution
        self.register('conv', nn.Conv2d)
        self.register('bn', nn.BatchNorm2d)
        self.register('relu', nn.ReLU)
        self.register('relu6', lambda **kw: (lambda x: nn.relu6(x)))
        self.register('lrelu', LeakyReLU)
        self.register('dropout', nn.Dropout)
        self.register('dropout2d', nn.Dropout2d)
        self.register('sine', Sine)
        self.register('relusine', ReLUSine)

    def register(self, name, unitf):
        self.unit[name] = unitf

    def __call__(self, name):
        if name is None:
            return None
        i = name.find('(')
        i = len(name) if i == -1 else i
        t = name[:i]
        f = self.unit[t]
        args = name[i:].strip('()')
        if len(args) == 0:
            args = {}
            return f
        else:
            args = args.split('=')
            args = [[','.join(i.split(',')[:-1]), i.split(',')[-1]] for i in args]
            args = list(itertools.chain.from_iterable(args))
            args = [i.strip() for i in args if len(i) > 0]
            kwargs = {}
            for k, v in zip(args[::2], args[1::2]):
                if v[0] == '(' and v[-1] == ')':
                    kwargs[k] = tuple([str2value(i) for i in v.strip('()').split(',')])
                elif v[0] == '[' and v[-1] == ']':
                    kwargs[k] = [str2value(i) for i in v.strip('[]').split(',')]
                else:
                    kwargs[k] = str2value(v)
            return functools.partial(f, **kwargs)

class LeakyReLU(nn.Module):
    def __init__(self, negative_slope=0.01):
        super().__init__()
        self.negative_slope = float(negative_slope)

    def execute(self, x):
        return nn.leaky_relu(x, scale=self.negative_slope)

class Sine(object):
    def __init__(self, freq, gain=1):
        self.freq = freq
        self.gain = gain
        self.repr = f'sine(freq={freq}, gain={gain})'

    def __call__(self, x, gain=1):
        act_gain = self.gain * gain
        return jt.sin(self.freq * x) * act_gain

    def __repr__(self):
        return self.repr

class ReLUSine(nn.Module):
    def __init__(self):
        super().__init__()

    def execute(self, x):
        a = jt.sin(30 * x)
        b = nn.relu(x)
        return a + b
    
@register('lrelu_agc')
class lrelu_agc(object):
    """
    The lrelu layer with alpha, gain and clamp
    """
    def __init__(self, alpha=0.1, gain=1, clamp=None):
        self.alpha = alpha
        if gain == 'sqrt_2':
            self.gain = float(np.sqrt(2))
        else:
            self.gain = gain
        self.clamp = clamp
        self.repr = f'lrelu_agc(alpha={alpha}, gain={gain}, clamp={clamp})'

    def __call__(self, x, gain=1):
        # Jittor: nn.leaky_relu(x, scale=...) 
        x = nn.leaky_relu(x, scale=self.alpha)

        act_gain = self.gain * gain
        act_clamp = self.clamp * gain if self.clamp is not None else None

        if act_gain != 1:
            x = x * act_gain
        if act_clamp is not None:
            # Jittor clamp: x.clamp(min_v=..., max_v=...) :contentReference[oaicite:7]{index=7}
            x = x.clamp(min_v=-act_clamp, max_v=act_clamp)
        return x

    def __repr__(self):
        return self.repr


####################
# spatial encoding #
####################

@register('se')
class SpatialEncoding(nn.Module):
    def __init__(self,
                 in_dim,
                 out_dim,
                 sigma=6,
                 cat_input=True,
                 require_grad=False):
        super().__init__()
        assert out_dim % (2 * in_dim) == 0, "dimension must be dividable"

        n = out_dim // 2 // in_dim
        m = 2 ** np.linspace(0, sigma, n)
        m = np.stack([m] + [np.zeros_like(m)] * (in_dim - 1), axis=-1)
        m = np.concatenate([np.roll(m, i, axis=-1) for i in range(in_dim)], axis=0)

        emb = jt.array(m).float32()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.sigma = sigma
        self.cat_input = cat_input
        self.require_grad = require_grad

        if require_grad:
            # 作为 Module 成员 Var，会被当作 Parameter（Jittor 兼容说明） :contentReference[oaicite:8]{index=8}
            self.emb = emb
            self.emb.requires_grad = True
        else:
            # 下划线前缀避免被当作 Parameter :contentReference[oaicite:9]{index=9}
            self._emb = emb
            self._emb.requires_grad = False

    def _get_emb(self):
        return self.emb if self.require_grad else self._emb

    def execute(self, x, format='[n x c]'):
        """
        Args:
            x: [n x m1], m1 usually is 2
        Outputs:
            z: [n x m2]
        """
        if format == '[bs x c x 2D]':
            xshape = x.shape
            x = x.permute(0, 2, 3, 1)  # Jittor 的 transpose/permute 接口 :contentReference[oaicite:10]{index=10}
            x = x.contiguous().reshape((-1, x.shape[-1]))  # contiguous 有 jt.contiguous/Var.contiguous :contentReference[oaicite:11]{index=11}
        elif format == '[n x c]':
            pass
        else:
            raise ValueError

        emb = self._get_emb()
        # y = x @ emb.T
        # Jittor: transpose/permute 是统一接口，可用 (1,0) swap :contentReference[oaicite:12]{index=12}
        y = jt.matmul(x, emb.transpose(1, 0))

        if self.cat_input:
            z = jt.concat([x, jt.sin(y), jt.cos(y)], dim=-1)
        else:
            z = jt.concat([jt.sin(y), jt.cos(y)], dim=-1)

        if format == '[bs x c x 2D]':
            z = z.reshape((xshape[0], xshape[2], xshape[3], -1))
            z = z.permute(0, 3, 1, 2).contiguous()
        return z

    def extra_repr(self):
        return (f"SpatialEncoding (in={self.in_dim}, out={self.out_dim}, sigma={self.sigma}, "
                f"cat_input={self.cat_input}, require_grad={self.require_grad})")


@register('rffe')
class RFFEncoding(SpatialEncoding):
    """
    Random Fourier Features
    """
    def __init__(self,
                 in_dim,
                 out_dim,
                 sigma=6,
                 cat_input=True,
                 require_grad=False):
        super().__init__(in_dim, out_dim, sigma, cat_input, require_grad)

        n = out_dim // 2
        m = np.random.normal(0, sigma, size=(n, in_dim))
        emb = jt.array(m).float32()

        if require_grad:
            self.emb = emb
            self.emb.requires_grad = True
        else:
            self._emb = emb
            self._emb.requires_grad = False


##########
# helper #
##########

def freeze(net):
    # 尽量贴近 PyTorch 行为：BN eval + 所有参数不求导
    if hasattr(net, "modules"):
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                if hasattr(m, "eval"):
                    m.eval()
    if getattr(net, "parameters", None) is not None:
        for p in net.parameters():
            # Jittor Var 有 requires_grad 属性（Parameter 兼容实现里直接写 data.requires_grad） :contentReference[oaicite:13]{index=13}
            p.requires_grad = False
    return net


def common_init(m):
    # Conv / ConvTranspose 的类名可能因版本略有差异，这里做“存在即用”的兼容
    conv_types = []
    for name in ["Conv2d", "ConvTranspose2d"]:
        if hasattr(nn, name):
            conv_types.append(getattr(nn, name))
    bn_types = [nn.BatchNorm2d] if hasattr(nn, "BatchNorm2d") else []

    if conv_types and isinstance(m, tuple(conv_types)):
        # jittor.init.kaiming_normal_ / constant_ 等 :contentReference[oaicite:14]{index=14}
        init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if hasattr(m, "bias") and m.bias is not None:
            init.constant_(m.bias, 0)
    elif bn_types and isinstance(m, tuple(bn_types)):
        if hasattr(m, "weight") and m.weight is not None:
            init.constant_(m.weight, 1)
        if hasattr(m, "bias") and m.bias is not None:
            init.constant_(m.bias, 0)


def init_module(module):
    if isinstance(module, (list, tuple)):
        module_list = list(module)
    else:
        module_list = [module]

    for mi in module_list:
        if hasattr(mi, "modules"):
            for mii in mi.modules():
                common_init(mii)
        else:
            common_init(mi)


def get_total_param(net):
    if getattr(net, 'parameters', None) is None:
        return 0
    total = 0
    for p in net.parameters():
        total += int(p.numel())
    return total


def get_total_param_sum(net):
    if getattr(net, 'parameters', None) is None:
        return 0
    with jt.no_grad():
        s = 0.0
        for p in net.parameters():
            s += float(np.sum(p.numpy()))
    return s