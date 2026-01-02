from abc import abstractmethod
import copy
from functools import partial
from typing import Optional, Sequence, Union

import numpy as np
import jittor as jt
from jittor import nn

from lib.model_zoo.common.jt_get_model import register

from .jt_diffusion_utils import checkpoint, timestep_embedding
from .jt_attention import SpatialTransformer


def conv_nd(dims: int, *args, **kwargs):
    if dims == 2:
        return nn.Conv2d(*args, **kwargs)
    raise ValueError(f"unsupported dims: {dims}")


def linear(*args, **kwargs):
    return nn.Linear(*args, **kwargs)


def avg_pool_nd(dims: int, *args, **kwargs):
    if dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    raise ValueError(f"unsupported dims: {dims}")


def zero_module(module: nn.Module) -> nn.Module:
    with jt.no_grad():
        for p in module.parameters():
            p.update(jt.zeros_like(p))
    return module


def normalization(channels: int) -> nn.Module:
    return nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6, affine=True)


class TimestepBlock(nn.Module):
    @abstractmethod
    def execute(self, x: jt.Var, emb: jt.Var):
        pass


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    def execute(self, x: jt.Var, emb: jt.Var, context: Optional[jt.Var] = None):
        for layer in self.layers.values():
            # Jittor's nn.Sequential may store layer names (str) instead of module instances.
            if isinstance(layer, str):
                layer = getattr(self, layer)
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            elif isinstance(layer, SpatialTransformer):
                x = layer(x, context)
            else:
                x = layer(x)
        return x


def _seq_layer(seq: nn.Sequential, idx: int):
    layer = seq.layers[idx]
    if isinstance(layer, str):
        return getattr(seq, layer)
    return layer


class Upsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool, dims: int = 2, out_channels: Optional[int] = None, padding: int = 1):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = bool(use_conv)
        self.dims = dims
        if self.use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=padding)

    def execute(self, x: jt.Var) -> jt.Var:
        assert x.shape[1] == self.channels
        x = nn.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool, dims: int = 2, out_channels: Optional[int] = None, padding: int = 1):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = bool(use_conv)
        self.dims = dims
        stride = 2
        if self.use_conv:
            self.op = conv_nd(dims, self.channels, self.out_channels, 3, stride=stride, padding=padding)
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def execute(self, x: jt.Var) -> jt.Var:
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: Optional[int] = None,
        use_conv: bool = False,
        use_scale_shift_norm: bool = False,
        dims: int = 2,
        use_checkpoint: bool = False,
        up: bool = False,
        down: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = float(dropout)
        self.out_channels = out_channels or channels
        self.use_conv = bool(use_conv)
        self.use_checkpoint = bool(use_checkpoint)
        self.use_scale_shift_norm = bool(use_scale_shift_norm)

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )

        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=self.dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif self.use_conv:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 3, padding=1)
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def execute(self, x: jt.Var, emb: jt.Var) -> jt.Var:
        # For inference-first MVP, ignore gradient checkpointing.
        return self._forward(x, emb)

    def _forward(self, x: jt.Var, emb: jt.Var) -> jt.Var:
        if self.updown:
            # split Sequential: [norm, silu, conv]
            in_layers = list(self.in_layers.layers.values())
            h = _seq_layer(self.in_layers, 0)(x)
            h = _seq_layer(self.in_layers, 1)(h)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = _seq_layer(self.in_layers, 2)(h)
        else:
            h = self.in_layers(x)

        emb_out = self.emb_layers(emb)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out.unsqueeze(-1)

        if self.use_scale_shift_norm:
            scale, shift = jt.misc.chunk(emb_out, 2, dim=1)
            out_layers = list(self.out_layers.layers.values())
            h = _seq_layer(self.out_layers, 0)(h) * (1 + scale) + shift
            h = _seq_layer(self.out_layers, 1)(h)
            h = _seq_layer(self.out_layers, 2)(h)
            h = _seq_layer(self.out_layers, 3)(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)

        return self.skip_connection(x) + h


class FCBlock(TimestepBlock):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: Optional[int] = None,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.channels = int(channels)
        self.emb_channels = int(emb_channels)
        self.dropout = float(dropout)
        self.out_channels = int(out_channels or channels)
        self.use_checkpoint = bool(use_checkpoint)

        self.in_layers = nn.Sequential(
            normalization(self.channels),
            nn.SiLU(),
            nn.Conv2d(self.channels, self.out_channels, 1, padding=0),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(self.emb_channels, self.out_channels),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=self.dropout),
            zero_module(nn.Conv2d(self.out_channels, self.out_channels, 1, padding=0)),
        )

        if self.out_channels == self.channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = nn.Conv2d(self.channels, self.out_channels, 1, padding=0)

    def execute(self, x: jt.Var, emb: jt.Var) -> jt.Var:
        if len(x.shape) == 2:
            x4 = x[:, :, None, None]
            y = checkpoint(self._forward, (x4, emb), self.parameters(), self.use_checkpoint)
            return y[:, :, 0, 0]
        if len(x.shape) == 4:
            return checkpoint(self._forward, (x, emb), self.parameters(), self.use_checkpoint)
        raise ValueError(f"FCBlock expects 2D or 4D input, got shape={tuple(x.shape)}")

    def _forward(self, x: jt.Var, emb: jt.Var) -> jt.Var:
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb)
        try:
            emb_out = emb_out.cast(h.dtype)
        except Exception:
            pass
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out.unsqueeze(-1)
        h = h + emb_out
        h = self.out_layers(h)
        return self.skip_connection(x) + h


class Linear_MultiDim(nn.Linear):
    def __init__(self, in_features, out_features, *args, **kwargs):
        in_features = [in_features] if isinstance(in_features, int) else list(in_features)
        out_features = [out_features] if isinstance(out_features, int) else list(out_features)
        self.in_features_multidim = in_features
        self.out_features_multidim = out_features
        super().__init__(int(np.array(in_features).prod()), int(np.array(out_features).prod()), *args, **kwargs)

    def execute(self, x: jt.Var) -> jt.Var:
        shape = list(x.shape)
        n = len(shape) - len(self.in_features_multidim)
        x = x.reshape(shape[:n] + [self.in_features])
        y = super().execute(x)
        y = y.reshape(shape[:n] + list(self.out_features_multidim))
        return y


class FCBlock_MultiDim(FCBlock):
    def __init__(
        self,
        channels,
        emb_channels: int,
        dropout: float,
        out_channels=None,
        use_checkpoint: bool = False,
    ):
        channels = [channels] if isinstance(channels, int) else list(channels)
        channels_all = int(np.array(channels).prod())
        self.channels_multidim = channels

        if out_channels is not None:
            out_channels = [out_channels] if isinstance(out_channels, int) else list(out_channels)
            out_channels_all = int(np.array(out_channels).prod())
            self.out_channels_multidim = out_channels
        else:
            out_channels_all = channels_all
            self.out_channels_multidim = self.channels_multidim

        self.channels = channels
        super().__init__(
            channels=channels_all,
            emb_channels=emb_channels,
            dropout=dropout,
            out_channels=out_channels_all,
            use_checkpoint=use_checkpoint,
        )

    def execute(self, x: jt.Var, emb: jt.Var) -> jt.Var:
        shape = list(x.shape)
        n = len(self.channels_multidim)
        # reshape (..., C, S, 1) -> (..., C*S*1, 1, 1)
        x = x.reshape(shape[0:-n] + [int(np.array(self.channels_multidim).prod()), 1, 1])
        x = x.reshape([-1, int(np.array(self.channels_multidim).prod()), 1, 1])
        y = checkpoint(self._forward, (x, emb), self.parameters(), self.use_checkpoint)
        y = y.reshape(shape[0:-n] + [-1])
        y = y.reshape(shape[0:-n] + list(self.out_channels_multidim))
        return y


@register('openai_unet_0d_next')
class UNetModel0D_Next(nn.Module):
    def __init__(
        self,
        input_channels: int,
        model_channels: int,
        output_channels: int,
        context_dim: int = 768,
        num_noattn_blocks=(2, 2, 2, 2),
        channel_mult=(1, 2, 4, 8),
        second_dim=(4, 4, 4, 4),
        with_attn=(True, True, True, False),
        num_heads: int = 8,
        num_head_channels: Optional[int] = None,
        use_checkpoint: bool = False,
        parts: Union[str, Sequence[str]] = ('global', 'data', 'context'),
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.model_channels = int(model_channels)
        self.output_channels = int(output_channels)
        self.context_dim = int(context_dim)
        self.num_noattn_blocks = list(num_noattn_blocks)
        self.channel_mult = list(channel_mult)
        self.second_dim = list(second_dim)
        self.with_attn = list(with_attn)
        self.num_heads = int(num_heads)
        self.num_head_channels = num_head_channels
        self.use_checkpoint = bool(use_checkpoint)

        assert (self.num_heads is None) + (self.num_head_channels is None) == 1

        self.parts = list(parts) if isinstance(parts, (list, tuple)) else [parts]
        self.glayer_included = 'global' in self.parts
        self.dlayer_included = 'data' in self.parts
        self.clayer_included = 'context' in self.parts
        self.layer_sequence_ordering = []

        time_embed_dim = self.model_channels * 4
        if self.glayer_included:
            self.time_embed = nn.Sequential(
                linear(self.model_channels, time_embed_dim),
                nn.SiLU(),
                linear(time_embed_dim, time_embed_dim),
            )

        if self.dlayer_included:
            self.data_blocks = nn.ModuleList([])
            FCBlockDefault = partial(FCBlock_MultiDim, dropout=0.0, use_checkpoint=self.use_checkpoint)
        else:
            def FCBlockDefault(*args, **kwargs):
                return None

        if self.clayer_included:
            self.context_blocks = nn.ModuleList([])
            CrossAttnDefault = partial(SpatialTransformer, context_dim=self.context_dim, disable_self_attn=False)
        else:
            def CrossAttnDefault(*args, **kwargs):
                return None

        sdim = int(self.second_dim[0])
        current_channel = [self.model_channels, sdim, 1]
        one_layer = Linear_MultiDim([self.input_channels], current_channel, bias=True)
        self.add_data_layer(one_layer)
        self.layer_sequence_ordering.append('save_hidden_feature')
        input_block_channels = [current_channel]

        for level_idx, (mult, sdim) in enumerate(zip(self.channel_mult, self.second_dim)):
            for _ in range(int(self.num_noattn_blocks[level_idx])):
                layer = FCBlockDefault(
                    current_channel,
                    time_embed_dim,
                    out_channels=[int(mult) * self.model_channels, int(sdim), 1],
                )
                self.add_data_layer(layer)
                current_channel = [int(mult) * self.model_channels, int(sdim), 1]

                if bool(self.with_attn[level_idx]):
                    d_head, n_heads = self.get_d_head_n_heads(current_channel[0])
                    layer = CrossAttnDefault(in_channels=current_channel[0], d_head=d_head, n_heads=n_heads)
                    self.add_context_layer(layer)

                input_block_channels.append(current_channel)
                self.layer_sequence_ordering.append('save_hidden_feature')

            if level_idx != len(self.channel_mult) - 1:
                layer = Linear_MultiDim(current_channel, current_channel, bias=True)
                self.add_data_layer(layer)
                input_block_channels.append(current_channel)
                self.layer_sequence_ordering.append('save_hidden_feature')

        self.i_order = list(self.layer_sequence_ordering)
        self.layer_sequence_ordering = []

        self.add_data_layer(FCBlockDefault(current_channel, time_embed_dim))
        d_head, n_heads = self.get_d_head_n_heads(current_channel[0])
        self.add_context_layer(CrossAttnDefault(in_channels=current_channel[0], d_head=d_head, n_heads=n_heads))
        self.add_data_layer(FCBlockDefault(current_channel, time_embed_dim))

        self.m_order = list(self.layer_sequence_ordering)
        self.layer_sequence_ordering = []

        for level_idx, (mult, sdim) in list(enumerate(zip(self.channel_mult, self.second_dim)))[::-1]:
            for _ in range(int(self.num_noattn_blocks[level_idx]) + 1):
                self.layer_sequence_ordering.append('load_hidden_feature')
                extra_channel = input_block_channels.pop()
                layer = FCBlockDefault(
                    [current_channel[0] + extra_channel[0]] + current_channel[1:],
                    time_embed_dim,
                    out_channels=[int(mult) * self.model_channels, int(sdim), 1],
                )
                self.add_data_layer(layer)
                current_channel = [int(mult) * self.model_channels, int(sdim), 1]

                if bool(self.with_attn[level_idx]):
                    d_head, n_heads = self.get_d_head_n_heads(current_channel[0])
                    layer = CrossAttnDefault(in_channels=current_channel[0], d_head=d_head, n_heads=n_heads)
                    self.add_context_layer(layer)

            if level_idx != 0:
                layer = Linear_MultiDim(current_channel, current_channel, bias=True)
                self.add_data_layer(layer)

        layer = nn.Sequential(
            normalization(current_channel[0]),
            nn.SiLU(),
            zero_module(Linear_MultiDim(current_channel, [self.output_channels], bias=True)),
        )
        self.add_data_layer(layer)

        self.o_order = list(self.layer_sequence_ordering)
        self.layer_order = list(self.i_order + self.m_order + self.o_order)
        del self.layer_sequence_ordering

        self.parameter_group = {}
        if self.glayer_included:
            self.parameter_group['global'] = self.time_embed
        if self.dlayer_included:
            self.parameter_group['data'] = self.data_blocks
        if self.clayer_included:
            self.parameter_group['context'] = self.context_blocks

    def get_d_head_n_heads(self, ch: int):
        if self.num_head_channels is None:
            d_head = ch // self.num_heads
            n_heads = self.num_heads
        else:
            d_head = int(self.num_head_channels)
            n_heads = ch // int(self.num_head_channels)
        return d_head, n_heads

    def add_data_layer(self, layer):
        if self.dlayer_included:
            if layer is None:
                raise ValueError("data layer is None")
            if not isinstance(layer, (list, tuple)):
                layer = [layer]
            self.data_blocks.append(TimestepEmbedSequential(*layer))
        self.layer_sequence_ordering.append('d')

    def add_context_layer(self, layer):
        if self.clayer_included:
            if layer is None:
                raise ValueError("context layer is None")
            if not isinstance(layer, (list, tuple)):
                layer = [layer]
            self.context_blocks.append(TimestepEmbedSequential(*layer))
        self.layer_sequence_ordering.append('c')

    def execute(self, x: jt.Var, timesteps: jt.Var, context: jt.Var) -> jt.Var:
        hs = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        try:
            t_emb = t_emb.cast(x.dtype)
        except Exception:
            pass
        try:
            w = _seq_layer(self.time_embed, 0).weight
            t_emb = t_emb.cast(w.dtype)
        except Exception:
            pass
        emb = self.time_embed(t_emb)

        d_iter = iter(self.data_blocks)
        c_iter = iter(self.context_blocks)

        h = x
        for ltype in self.i_order:
            if ltype == 'd':
                h = next(d_iter)(h, emb, None)
            elif ltype == 'c':
                h = next(c_iter)(h, emb, context)
            elif ltype == 'save_hidden_feature':
                hs.append(h)

        for ltype in self.m_order:
            if ltype == 'd':
                h = next(d_iter)(h, emb, None)
            elif ltype == 'c':
                h = next(c_iter)(h, emb, context)

        for ltype in self.o_order:
            if ltype == 'load_hidden_feature':
                h = jt.concat([h, hs.pop()], dim=1)
            elif ltype == 'd':
                h = next(d_iter)(h, emb, None)
            elif ltype == 'c':
                h = next(c_iter)(h, emb, context)

        return h


@register('openai_unet_2d_next')
class UNetModel2D_Next(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        num_res_blocks: Union[int, Sequence[int]],
        attention_resolutions: Sequence[int],
        context_dim: int,
        dropout: float = 0.0,
        channel_mult: Sequence[int] = (1, 2, 4, 8),
        conv_resample: bool = True,
        use_checkpoint: bool = False,
        num_heads: int = 8,
        num_head_channels: Optional[int] = None,
        parts: Union[str, Sequence[str]] = ('global', 'data', 'context'),
    ):
        super().__init__()

        self.in_channels = int(in_channels)
        self.model_channels = int(model_channels)
        self.out_channels = int(out_channels)

        if isinstance(num_res_blocks, int):
            self.num_res_blocks = [int(num_res_blocks)] * len(channel_mult)
        else:
            if len(num_res_blocks) != len(channel_mult):
                raise ValueError("num_res_blocks must be int or list/tuple matching channel_mult")
            self.num_res_blocks = list(num_res_blocks)

        self.attention_resolutions = list(attention_resolutions)
        self.context_dim = int(context_dim)
        self.dropout = float(dropout)
        self.channel_mult = list(channel_mult)
        self.conv_resample = bool(conv_resample)
        self.use_checkpoint = bool(use_checkpoint)
        self.num_heads = int(num_heads)
        self.num_head_channels = num_head_channels

        assert (num_heads is None) + (num_head_channels is None) == 1

        self.parts = list(parts) if isinstance(parts, (list, tuple)) else [parts]
        self.glayer_included = 'global' in self.parts
        self.dlayer_included = 'data' in self.parts
        self.clayer_included = 'context' in self.parts
        self.layer_sequence_ordering = []

        time_embed_dim = self.model_channels * 4
        if self.glayer_included:
            self.time_embed = nn.Sequential(
                linear(self.model_channels, time_embed_dim),
                nn.SiLU(),
                linear(time_embed_dim, time_embed_dim),
            )

        if self.dlayer_included:
            self.data_blocks = nn.ModuleList([])
            ResBlockDefault = partial(
                ResBlock,
                emb_channels=time_embed_dim,
                dropout=self.dropout,
                dims=2,
                use_checkpoint=self.use_checkpoint,
                use_scale_shift_norm=False,
            )
        else:
            def ResBlockDefault(*args, **kwargs):
                return None

        if self.clayer_included:
            self.context_blocks = nn.ModuleList([])
            CrossAttnDefault = partial(
                SpatialTransformer,
                context_dim=self.context_dim,
                disable_self_attn=False,
            )
        else:
            def CrossAttnDefault(*args, **kwargs):
                return None

        self.add_data_layer(conv_nd(2, self.in_channels, self.model_channels, 3, padding=1))
        self.layer_sequence_ordering.append('save_hidden_feature')
        input_block_chans = [self.model_channels]

        ch = self.model_channels
        ds = 1
        for level, mult in enumerate(self.channel_mult):
            for _ in range(self.num_res_blocks[level]):
                layer = ResBlockDefault(channels=ch, out_channels=mult * self.model_channels)
                self.add_data_layer(layer)
                ch = mult * self.model_channels

                if ds in self.attention_resolutions:
                    d_head, n_heads = self.get_d_head_n_heads(ch)
                    layer = CrossAttnDefault(in_channels=ch, d_head=d_head, n_heads=n_heads)
                    self.add_context_layer(layer)

                input_block_chans.append(ch)
                self.layer_sequence_ordering.append('save_hidden_feature')

            if level != len(self.channel_mult) - 1:
                layer = Downsample(ch, use_conv=True, dims=2, out_channels=ch)
                self.add_data_layer(layer)
                input_block_chans.append(ch)
                self.layer_sequence_ordering.append('save_hidden_feature')
                ds *= 2

        self.i_order = list(self.layer_sequence_ordering)
        self.layer_sequence_ordering = []

        self.add_data_layer(ResBlockDefault(channels=ch))
        d_head, n_heads = self.get_d_head_n_heads(ch)
        self.add_context_layer(CrossAttnDefault(in_channels=ch, d_head=d_head, n_heads=n_heads))
        self.add_data_layer(ResBlockDefault(channels=ch))

        self.m_order = list(self.layer_sequence_ordering)
        self.layer_sequence_ordering = []

        for level, mult in list(enumerate(self.channel_mult))[::-1]:
            for _ in range(self.num_res_blocks[level] + 1):
                self.layer_sequence_ordering.append('load_hidden_feature')
                ich = input_block_chans.pop()
                layer = ResBlockDefault(channels=ch + ich, out_channels=self.model_channels * mult)
                ch = self.model_channels * mult
                self.add_data_layer(layer)

                if ds in self.attention_resolutions:
                    d_head, n_heads = self.get_d_head_n_heads(ch)
                    layer = CrossAttnDefault(in_channels=ch, d_head=d_head, n_heads=n_heads)
                    self.add_context_layer(layer)

            if level != 0:
                layer = Upsample(ch, self.conv_resample, dims=2, out_channels=ch)
                self.add_data_layer(layer)
                ds //= 2

        layer = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(2, self.model_channels, self.out_channels, 3, padding=1)),
        )
        self.add_data_layer(layer)

        self.o_order = list(self.layer_sequence_ordering)
        self.layer_order = list(self.i_order + self.m_order + self.o_order)
        del self.layer_sequence_ordering

        self.parameter_group = {}
        if self.glayer_included:
            self.parameter_group['global'] = self.time_embed
        if self.dlayer_included:
            self.parameter_group['data'] = self.data_blocks
        if self.clayer_included:
            self.parameter_group['context'] = self.context_blocks

    def get_d_head_n_heads(self, ch: int):
        if self.num_head_channels is None:
            d_head = ch // self.num_heads
            n_heads = self.num_heads
        else:
            d_head = int(self.num_head_channels)
            n_heads = ch // int(self.num_head_channels)
        return d_head, n_heads

    def add_data_layer(self, layer):
        if self.dlayer_included:
            if layer is None:
                raise ValueError("data layer is None")
            if not isinstance(layer, (list, tuple)):
                layer = [layer]
            self.data_blocks.append(TimestepEmbedSequential(*layer))
        self.layer_sequence_ordering.append('d')

    def add_context_layer(self, layer):
        if self.clayer_included:
            if layer is None:
                raise ValueError("context layer is None")
            if not isinstance(layer, (list, tuple)):
                layer = [layer]
            self.context_blocks.append(TimestepEmbedSequential(*layer))
        self.layer_sequence_ordering.append('c')

    def execute(self, x: jt.Var, timesteps: jt.Var, context: jt.Var) -> jt.Var:
        # Full forward using internal orders (for standalone inference).
        hs = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        # Always align timestep embedding dtype to activations. This prevents mixed-dtype
        # matmul in Jittor Linear (notably when running fp16 CUDA checkpoints).
        try:
            t_emb = t_emb.cast(x.dtype)
        except Exception:
            pass
        # Keep dtype consistent with time embedding weights (important for CUDA + fp16 checkpoints).
        try:
            w = _seq_layer(self.time_embed, 0).weight
            t_emb = t_emb.cast(w.dtype)
        except Exception:
            pass
        emb = self.time_embed(t_emb)

        d_iter = iter(self.data_blocks)
        c_iter = iter(self.context_blocks)

        h = x
        for ltype in self.i_order:
            if ltype == 'd':
                h = next(d_iter)(h, emb, context)
            elif ltype == 'c':
                h = next(c_iter)(h, emb, context)
            elif ltype == 'save_hidden_feature':
                hs.append(h)

        for ltype in self.m_order:
            if ltype == 'd':
                h = next(d_iter)(h, emb, context)
            elif ltype == 'c':
                h = next(c_iter)(h, emb, context)

        for ltype in self.o_order:
            if ltype == 'load_hidden_feature':
                h = jt.concat([h, hs.pop()], dim=1)
            elif ltype == 'd':
                h = next(d_iter)(h, emb, context)
            elif ltype == 'c':
                h = next(c_iter)(h, emb, context)

        return h
