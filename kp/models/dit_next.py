"""Kokona-Vega 单流 DiT 主干（S4-Next v2）：
DiT-Air 共享 adaLN + EDiT(2D RoPE / 2D 压缩 / text_mask) + SwiGLU Mix-FFN
+ 原生参考图通道 (ref_x) + REPA 投影头 + Patch-Masking + Improved MeanFlow。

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
from .common import RMSNorm, TimestepEmbedding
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


def _build_rope_2d(
    h: int, w: int, head_dim: int, device: torch.device, dtype: torch.dtype,
    x_offset: int = 0, y_offset: int = 0, theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """构造 2D RoPE 旋转表（支持坐标偏移，用于参考图拼接而不与画布撞车），返回 `[H*W, head_dim]`。"""
    half = head_dim // 2
    quarter = max(1, half // 2)
    freqs = 1.0 / (theta ** (torch.arange(0, quarter, device=device, dtype=torch.float32) / quarter))

    ys = torch.arange(y_offset, y_offset + h, device=device, dtype=torch.float32)
    xs = torch.arange(x_offset, x_offset + w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ang_y = gy.reshape(-1, 1) * freqs.unsqueeze(0)
    ang_x = gx.reshape(-1, 1) * freqs.unsqueeze(0)

    ang = torch.cat([ang_y, ang_y, ang_x, ang_x], dim=-1)
    if ang.shape[-1] < head_dim:
        ang = F.pad(ang, (0, head_dim - ang.shape[-1]))
    elif ang.shape[-1] > head_dim:
        ang = ang[:, :head_dim]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 `[B, H, N, Dh]` 施加 2D RoPE。`cos/sin` 支持 `[N, Dh]` 或 `[B, N, Dh]`。"""
    if cos.dim() == 2:
        cos_e = cos.unsqueeze(0).unsqueeze(0)
        sin_e = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos_e = cos.unsqueeze(1)
        sin_e = sin.unsqueeze(1)
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos_e + rot * sin_e


class LinearCompressedSelfAttn(nn.Module):
    """EDiT 图像内自注意力：集成 2D RoPE；仅在 N >= min_compress_tokens 时做 2D 2×2 空间压缩。"""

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

    def forward(
        self,
        x: torch.Tensor,
        rope: Tuple[torch.Tensor, torch.Tensor],
        hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, N, H, Dh)).transpose(1, 2)
        k = self.k_norm(k.view(B, N, H, Dh)).transpose(1, 2)
        v = v.view(B, N, H, Dh).transpose(1, 2)

        cos, sin = rope
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        r = self.compress_ratio
        if r > 1 and N >= self.min_compress_tokens:
            if hw is not None and hw[0] % 2 == 0 and hw[1] % 2 == 0:
                hg, wg = hw
                k2 = k.reshape(B, H, hg, wg, Dh).permute(0, 1, 4, 2, 3).reshape(B * H, Dh, hg, wg)
                v2 = v.reshape(B, H, hg, wg, Dh).permute(0, 1, 4, 2, 3).reshape(B * H, Dh, hg, wg)
                k = F.avg_pool2d(k2, kernel_size=2, stride=2).reshape(B, H, Dh, -1).transpose(2, 3)
                v = F.avg_pool2d(v2, kernel_size=2, stride=2).reshape(B, H, Dh, -1).transpose(2, 3)
            elif N % r == 0:
                k = k.reshape(B, H, N // r, r, Dh).mean(dim=3)
                v = v.reshape(B, H, N // r, r, Dh).mean(dim=3)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape(B, N, D))


class EDiTCrossAttn(nn.Module):
    """EDiT 图文跨模态标准点积注意力（支持 text_mask 屏蔽 pad 占位符）。"""

    def __init__(self, dim: int, heads: int, trainable: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = _gl(dim, dim, trainable=trainable)
        self.kv_proj = _gl(dim, 2 * dim, trainable=trainable)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = _gl(dim, dim, trainable=trainable)

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, D = img.shape
        L = txt.shape[1]
        H, Dh = self.heads, self.head_dim
        q = self.q_norm(self.q_proj(img).view(B, N, H, Dh)).transpose(1, 2)
        k, v = self.kv_proj(txt).chunk(2, dim=-1)
        k = self.k_norm(k.view(B, L, H, Dh)).transpose(1, 2)
        v = v.view(B, L, H, Dh).transpose(1, 2)

        attn_mask = None
        if text_mask is not None:
            m = text_mask.to(device=img.device, dtype=torch.bool)
            # 防止 CFG dropout 全零样本导致全 False 行 softmax 出 NaN
            empty = ~m.any(dim=1, keepdim=True)
            m = m | empty
            attn_mask = m[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out(out.transpose(1, 2).reshape(B, N, D))


class S4NextBlock(nn.Module):
    """DiT-Air 共享 9d adaLN + EDiT 混搭注意力（含 cross_attn 独立门控）+ SwiGLU Mix-FFN 块。"""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0,
                 compress_ratio: int = 4, trainable: bool = False):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.dim = dim
        self.hidden = hidden
        self.norm1 = RMSNorm(dim)
        self.self_attn = LinearCompressedSelfAttn(
            dim, heads, compress_ratio=compress_ratio, trainable=trainable,
        )
        self.norm_cross = RMSNorm(dim)
        self.cross_attn = EDiTCrossAttn(dim, heads, trainable=trainable)
        self.norm2 = RMSNorm(dim)
        # SwiGLU + 零初始化 3×3 Depthwise Conv Mix-FFN（强化局部细线条）
        self.w_gate = _gl(dim, hidden, trainable=trainable)
        self.w_up = _gl(dim, hidden, trainable=trainable)
        self.dw_conv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        nn.init.zeros_(self.dw_conv.weight)
        nn.init.zeros_(self.dw_conv.bias)
        self.w_down = _gl(hidden, dim, trainable=trainable)

        # 9d: self_attn (3) + cross_attn (3) + ffn (3)；门控初始化为温和 0.1 保证深层稳态
        self.layer_bias = nn.Parameter(torch.zeros(9 * dim))
        with torch.no_grad():
            self.layer_bias[2 * dim:3 * dim].fill_(0.1)
            self.layer_bias[5 * dim:6 * dim].fill_(0.1)
            self.layer_bias[8 * dim:9 * dim].fill_(0.1)

    def forward(
        self,
        x: torch.Tensor,
        txt: torch.Tensor,
        shared_mod: torch.Tensor,
        rope: Tuple[torch.Tensor, torch.Tensor],
        hw: Optional[Tuple[int, int]] = None,
        text_mask: Optional[torch.Tensor] = None,
        gen_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        mod = shared_mod + self.layer_bias
        s1, sc1, g1, sc, scc, gc, s2, sc2, g2 = mod.chunk(9, dim=-1)

        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        attn_hw = hw if gen_tokens is None else None
        x = x + g1.unsqueeze(1) * self.self_attn(h, rope=rope, hw=attn_hw)

        hc = self.norm_cross(x) * (1.0 + scc.unsqueeze(1)) + sc.unsqueeze(1)
        x = x + gc.unsqueeze(1) * self.cross_attn(hc, txt, text_mask=text_mask)

        h = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        mid = F.silu(self.w_gate(h)) * self.w_up(h)
        if hw is not None:
            hg, wg = hw
            B = mid.shape[0]
            if gen_tokens is None:
                m2 = mid.transpose(1, 2).reshape(B, self.hidden, hg, wg)
                mid = mid + self.dw_conv(m2).flatten(2).transpose(1, 2)
            else:
                mid_gen = mid[:, :gen_tokens]
                m2 = mid_gen.transpose(1, 2).reshape(B, self.hidden, hg, wg)
                mid_gen = mid_gen + self.dw_conv(m2).flatten(2).transpose(1, 2)
                mid = torch.cat([mid_gen, mid[:, gen_tokens:]], dim=1)
        x = x + g2.unsqueeze(1) * self.w_down(mid)
        return x


class S4NextDiT(nn.Module):
    """Kokona-Vega 单流 DiT 主干：DiT-Air + EDiT + SwiGLU Mix-FFN + 原生参考图 + REPA + MeanFlow。"""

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

        # DiT-Air：跨层共享 9d adaLN 投影
        self.shared_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 9 * d))
        nn.init.zeros_(self.shared_adaLN[-1].weight)
        nn.init.zeros_(self.shared_adaLN[-1].bias)

        self.blocks = nn.ModuleList([
            S4NextBlock(
                d, cfg.heads, mlp_ratio=cfg.mlp_ratio,
                compress_ratio=cfg.compress_ratio, trainable=trainable,
            )
            for _ in range(cfg.layers)
        ])
        self.repa_proj: Optional[nn.Module] = nn.Sequential(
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

    def strip_training_heads_(self) -> "S4NextDiT":
        """推理导出时一键剥离仅用于训练的 REPA 投影头，零冗余权重。"""
        self.repa_proj = None
        return self

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        r: Optional[torch.Tensor] = None,
        cfg_scale: Optional[torch.Tensor] = None,
        text_ctx: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        ref_x: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.0,
        return_repa: bool = False,
        grad_ckpt: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        N = tokens.shape[1]
        h = self.patch_embed(tokens)

        cos_2d, sin_2d = _build_rope_2d(H, W, self.cfg.head_dim, tokens.device, tokens.dtype)
        keep_idx = None
        hw: Optional[Tuple[int, int]] = (H, W)
        if mask_ratio > 0.0:
            keep_n = max(4, (int(round(N * (1.0 - mask_ratio))) // 4) * 4)
            perm = torch.rand(B, N, device=tokens.device).argsort(dim=1)
            keep_idx = perm[:, :keep_n]
            h = torch.gather(h, 1, keep_idx.unsqueeze(-1).expand(-1, -1, self.dim))
            dh = self.cfg.head_dim
            cos_2d = torch.gather(cos_2d.unsqueeze(0).expand(B, -1, -1), 1, keep_idx.unsqueeze(-1).expand(-1, -1, dh))
            sin_2d = torch.gather(sin_2d.unsqueeze(0).expand(B, -1, -1), 1, keep_idx.unsqueeze(-1).expand(-1, -1, dh))
            hw = None

        gen_tokens: Optional[int] = None
        if ref_x is not None:
            _, _, Hr, Wr = ref_x.shape
            ref_tok = ref_x.flatten(2).transpose(1, 2)
            h_ref = self.patch_embed(ref_tok)
            rcos, rsin = _build_rope_2d(
                Hr, Wr, self.cfg.head_dim, tokens.device, tokens.dtype, x_offset=W + 1,
            )
            gen_tokens = h.shape[1]
            h = torch.cat([h, h_ref], dim=1)
            if cos_2d.dim() == 2:
                cos_2d = torch.cat([cos_2d, rcos], dim=0)
                sin_2d = torch.cat([sin_2d, rsin], dim=0)
            else:
                cos_2d = torch.cat([cos_2d, rcos.unsqueeze(0).expand(B, -1, -1)], dim=1)
                sin_2d = torch.cat([sin_2d, rsin.unsqueeze(0).expand(B, -1, -1)], dim=1)

        rope = (cos_2d, sin_2d)
        r_eff = t if r is None else r
        cfg_eff = torch.ones_like(t) if cfg_scale is None else cfg_scale
        c = self.t_embed(t) + self.r_embed(r_eff) + self.cfg_embed(cfg_eff)
        shared_mod = self.shared_adaLN(c)

        txt_h = tokens.new_zeros((B, 1, self.dim)) if text_ctx is None else self.text_proj(text_ctx)

        repa_feat = None
        for idx, blk in enumerate(self.blocks):
            if grad_ckpt and self.training:
                h = checkpoint(
                    blk, h, txt_h, shared_mod, rope, hw, text_mask, gen_tokens,
                    use_reentrant=False,
                )
            else:
                h = blk(
                    h, txt_h, shared_mod, rope=rope, hw=hw,
                    text_mask=text_mask, gen_tokens=gen_tokens,
                )
            if return_repa and self.repa_proj is not None and idx == self.repa_layer:
                h_repa = h[:, :gen_tokens] if gen_tokens is not None else h
                repa_feat = self.repa_proj(h_repa)

        h_out = h[:, :gen_tokens] if gen_tokens is not None else h
        v_tok = self.out_proj(self.final_norm(h_out))
        if keep_idx is not None:
            return v_tok, repa_feat, keep_idx
        return v_tok.transpose(1, 2).reshape(B, C, H, W), repa_feat, None
