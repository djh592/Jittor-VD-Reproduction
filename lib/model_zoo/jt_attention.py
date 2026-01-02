import math
from typing import Optional

import jittor as jt
from jittor import nn


def exists(val) -> bool:
    return val is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def _max_neg_value(x: jt.Var) -> float:
    # jittor doesn't expose finfo; use a large negative sentinel.
    # For fp16, -1e4 is usually enough; for fp32, -1e9.
    return -1e4 if str(x.dtype) in ("float16", "fp16") else -1e9


class GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def execute(self, x: jt.Var) -> jt.Var:
        x = self.proj(x)
        x1, gate = jt.misc.chunk(x, 2, dim=-1)
        return x1 * nn.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, dim_out: Optional[int] = None, mult: int = 4, glu: bool = False, dropout: float = 0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)

        if not glu:
            self.project_in = nn.Sequential(
                nn.Linear(dim, inner_dim),
                nn.GELU(),
            )
        else:
            self.project_in = GEGLU(dim, inner_dim)

        self.net = nn.Sequential(
            self.project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out),
        )

    def execute(self, x: jt.Var) -> jt.Var:
        return self.net(x)


def Normalize(in_channels: int) -> nn.Module:
    return nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class CrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: Optional[int] = None, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout),
        )

    def execute(self, x: jt.Var, context: Optional[jt.Var] = None, mask: Optional[jt.Var] = None) -> jt.Var:
        # x: [b, n, query_dim]
        h = self.heads

        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        b, n, inner = q.shape
        d = inner // h

        def reshape_heads(t: jt.Var) -> jt.Var:
            # [b, n, h*d] -> [b*h, n, d]
            t = t.reshape([b, -1, h, d]).permute(0, 2, 1, 3)
            return t.reshape([b * h, -1, d])

        q = reshape_heads(q)
        k = reshape_heads(k)
        v = reshape_heads(v)

        # sim: [bh, n, m]
        sim = jt.matmul(q, k.permute(0, 2, 1)) * float(self.scale)

        if exists(mask):
            # mask: [b, m] (bool/int)
            mask = mask.reshape([b, -1])
            mask = mask.broadcast([b, h, mask.shape[1]], [1])
            mask = mask.reshape([b * h, 1, mask.shape[2]])
            sim = jt.where(mask > 0, sim, jt.full(sim.shape, _max_neg_value(sim), dtype=sim.dtype))

        attn = nn.softmax(sim, dim=-1)
        out = jt.matmul(attn, v)
        out = out.reshape([b, h, n, d]).permute(0, 2, 1, 3).reshape([b, n, h * d])
        return self.to_out(out)


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_head: int,
        dropout: float = 0.0,
        context_dim: Optional[int] = None,
        gated_ff: bool = True,
        disable_self_attn: bool = False,
    ):
        super().__init__()
        self.disable_self_attn = disable_self_attn
        self.attn1 = CrossAttention(
            query_dim=dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
            context_dim=context_dim if self.disable_self_attn else None,
        )
        self.attn2 = CrossAttention(
            query_dim=dim,
            context_dim=context_dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
        )
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def execute(self, x: jt.Var, context: Optional[jt.Var] = None) -> jt.Var:
        x = self.attn1(self.norm1(x), context=context if self.disable_self_attn else None) + x
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return x


class SpatialTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_heads: int,
        d_head: int,
        depth: int = 1,
        dropout: float = 0.0,
        context_dim: Optional[int] = None,
        disable_self_attn: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head

        self.norm = Normalize(in_channels)
        self.proj_in = nn.Conv2d(in_channels, inner_dim, kernel_size=1, stride=1, padding=0)
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    inner_dim,
                    n_heads,
                    d_head,
                    dropout=dropout,
                    context_dim=context_dim,
                    disable_self_attn=disable_self_attn,
                )
                for _ in range(depth)
            ]
        )
        self.proj_out = nn.Conv2d(inner_dim, in_channels, kernel_size=1, stride=1, padding=0)

        # initialize proj_out to zero like PyTorch zero_module
        with jt.no_grad():
            if hasattr(self.proj_out, "weight") and self.proj_out.weight is not None:
                self.proj_out.weight.update(jt.zeros_like(self.proj_out.weight))
            if hasattr(self.proj_out, "bias") and self.proj_out.bias is not None:
                self.proj_out.bias.update(jt.zeros_like(self.proj_out.bias))

    def execute(self, x: jt.Var, context: Optional[jt.Var] = None) -> jt.Var:
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        x = self.proj_in(x)
        x = x.permute(0, 2, 3, 1).reshape([b, h * w, x.shape[1]])
        for block in self.transformer_blocks:
            x = block(x, context=context)
        x = x.reshape([b, h, w, -1]).permute(0, 3, 1, 2)
        x = self.proj_out(x)
        return x + x_in
