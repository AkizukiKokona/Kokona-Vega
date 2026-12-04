"""S4-Next 单流 DiT 主干（DiT-Air 共享 adaLN + EDiT 混搭注意力 + REPA + Patch-Masking + Improved MeanFlow）。

原生接入 `GatedLinear` 与 `CapabilityBus`，满足门控全 0 时与裸模型 bit-exact。
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..capability.bus import CapabilityBus, GatedLinear
from ..config import S4NextCfg, S4_NEXT_S
from .common import RMSNorm, TimestepEmbedding, sincos_2d
from .dit import freeze_backbone_

__all__ = [
    "LinearCompressedSelfAttn",
    "EDiTCrossAttn",
    "S4NextBlock",
    "S4NextDiT",
]


def _gl(in_f: int, out_f: int, std: float = 0.02, bias: bool = False,
        trainable: bool = False) -> GatedLinear:
    """构造 GatedLinear（trainable=False 时权重为 buffer，可挂能力包；预训练时可设 True）。"""
    w = torch.empty(out_f, in_f)
    nn.init.normal_(w, std=std / math.sqrt(max(1, in_f) / 64.0))
    b = torch.zeros(out_f) if bias else None
    return GatedLinear(w, b, trainable=trainable)


class LinearCompressedSelfAttn(nn.Module):
    """EDiT 图像内线性压缩自注意力（仅在高 token 网格 N >= min_compress_tokens 时压缩 K/V）。"""

    def __init__(self, dim: int, heads: int, compress_ratio: int = 4,
                 min_compress_tokens: int = 1024, trainable: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.compress_ratio = compress_ratio
        self.min_compress_tokens = min_compress_tokens
        self.qkv = _gl(dim, 3 * dim, trainable=trainable)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = _gl(dim, dim, trainable=trainable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, N, H, Dh)).transpose(1, 2)
        k = self.k_norm(k.view(B, N, H, Dh)).transpose(1, 2)
        v = v.view(B, N, H, Dh).transpose(1, 2)

        r = self.compress_ratio
        if r > 1 and N >= self.min_compress_tokens and N % r == 0:
            k = k.reshape(B, H, N // r, r, Dh).mean(dim=3)
            v = v.reshape(B, H, N // r, r, Dh).mean(dim=3)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape(B, N, D))


class EDiTCrossAttn(nn.Module):
    """EDiT 图文跨模态标准点积注意力（看提示词不偷懒）。"""

    def __init__(self, dim: int, heads: int, trainable: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = _gl(dim, dim, trainable=trainable)
        self.kv_proj = _gl(dim, 2 * dim, trainable=trainable)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = _gl(dim, dim, trainable=trainable)

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        B, N, D = img.shape
        L = txt.shape[1]
        H, Dh = self.heads, self.head_dim
        q = self.q_norm(self.q_proj(img).view(B, N, H, Dh)).transpose(1, 2)
        k, v = self.kv_proj(txt).chunk(2, dim=-1)
        k = self.k_norm(k.view(B, L, H, Dh)).transpose(1, 2)
        v = v.view(B, L, H, Dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape(B, N, D))


class S4NextBlock(nn.Module):
    """DiT-Air 共享 adaLN + EDiT 混搭注意力块。"""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.5,
                 compress_ratio: int = 4, trainable: bool = False):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = RMSNorm(dim)
        self.self_attn = LinearCompressedSelfAttn(
            dim, heads, compress_ratio=compress_ratio, trainable=trainable,
        )
        self.norm_cross = RMSNorm(dim)
        self.cross_attn = EDiTCrossAttn(dim, heads, trainable=trainable)
        self.norm2 = RMSNorm(dim)
        self.fc1 = _gl(dim, hidden, trainable=trainable)
        self.fc2 = _gl(hidden, dim, trainable=trainable)
        # DiT-Air：仅保留每层轻量 6d 偏置，不重复建 d->6d 稠密投影
        self.layer_bias = nn.Parameter(torch.zeros(6 * dim))

    def forward(self, x: torch.Tensor, txt: torch.Tensor,
                shared_mod: torch.Tensor) -> torch.Tensor:
        mod = shared_mod + self.layer_bias
        s1, sc1, g1, s2, sc2, g2 = mod.chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        x = x + (1.0 + g1.unsqueeze(1)) * self.self_attn(h)
        x = x + self.cross_attn(self.norm_cross(x), txt)
        h = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        x = x + (1.0 + g2.unsqueeze(1)) * self.fc2(F.silu(self.fc1(h)))
        return x


class S4NextDiT(nn.Module):
    """S4-Next 主干：DiT-Air + EDiT + REPA + Patch-Masking + Improved MeanFlow。"""

    def __init__(self, cfg: Optional[S4NextCfg] = None,
                 text_dim: Optional[int] = None,
                 trainable: bool = False):
        super().__init__()
        cfg = cfg or S4_NEXT_S
        self.cfg = cfg
        d = cfg.dim
        self.dim = d
        self.latent_ch = cfg.latent_ch
        self.repa_layer = cfg.repa_layer

        self.patch_embed = _gl(cfg.latent_ch, d, trainable=trainable)
        self.text_proj = _gl(text_dim or d, d, trainable=trainable)
        self.t_embed = TimestepEmbedding(d)
        self.r_embed = TimestepEmbedding(d)
        self.cfg_embed = TimestepEmbedding(d)

        # DiT-Air：跨层共享一套 adaLN 投影
        self.shared_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.shared_adaLN[-1].weight)
        nn.init.zeros_(self.shared_adaLN[-1].bias)

        self.blocks = nn.ModuleList([
            S4NextBlock(
                d, cfg.heads, mlp_ratio=cfg.mlp_ratio,
                compress_ratio=cfg.compress_ratio, trainable=trainable,
            )
            for _ in range(cfg.layers)
        ])
        # REPA 训练期投影头（return_repa=False 时不参与前向）
        self.repa_proj = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, cfg.repa_dim),
        )
        self.final_norm = RMSNorm(d)
        self.out_proj = _gl(d, cfg.latent_ch, trainable=trainable)
        self._bus = CapabilityBus(list(self.gated_linears().values()))
        if not trainable:
            freeze_backbone_(self)

    def gated_linears(self) -> Dict[str, GatedLinear]:
        return {n: m for n, m in self.named_modules() if isinstance(m, GatedLinear)}

    def capability_bus(self) -> CapabilityBus:
        return self._bus

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        r: Optional[torch.Tensor] = None,
        cfg_scale: Optional[torch.Tensor] = None,
        text_ctx: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.0,
        return_repa: bool = False,
        grad_ckpt: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """前向传播。

        `mask_ratio > 0` 时返回 `(v_tokens [B, N_keep, C], repa_feat, keep_idx)`；
        `mask_ratio == 0` 时返回 `(v_grid [B, C, H, W], repa_feat, None)`。
        """
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        N = tokens.shape[1]
        pos = sincos_2d(H, W, self.dim).to(device=tokens.device, dtype=tokens.dtype)
        h = self.patch_embed(tokens) + pos

        keep_idx = None
        if mask_ratio > 0.0:
            keep_n = max(4, (int(round(N * (1.0 - mask_ratio))) // 4) * 4)
            perm = torch.rand(B, N, device=tokens.device).argsort(dim=1)
            keep_idx = perm[:, :keep_n]
            h = torch.gather(h, 1, keep_idx.unsqueeze(-1).expand(-1, -1, self.dim))

        r_eff = t if r is None else r
        cfg_eff = torch.ones_like(t) if cfg_scale is None else cfg_scale
        c = self.t_embed(t) + self.r_embed(r_eff) + self.cfg_embed(cfg_eff)
        shared_mod = self.shared_adaLN(c)

        if text_ctx is None:
            txt_h = tokens.new_zeros((B, 1, self.dim))
        else:
            txt_h = self.text_proj(text_ctx)

        repa_feat = None
        for idx, blk in enumerate(self.blocks):
            if grad_ckpt and self.training:
                h = checkpoint(blk, h, txt_h, shared_mod, use_reentrant=False)
            else:
                h = blk(h, txt_h, shared_mod)
            if return_repa and idx == self.repa_layer:
                repa_feat = self.repa_proj(h)

        v_tok = self.out_proj(self.final_norm(h))
        if keep_idx is not None:
            return v_tok, repa_feat, keep_idx
        return v_tok.transpose(1, 2).reshape(B, C, H, W), repa_feat, None
