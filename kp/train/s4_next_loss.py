"""S4-Next 训练目标：Improved MeanFlow 速度匹配 + REPA 语义对齐损失。"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

__all__ = ["meanflow_repa_loss"]


def meanflow_repa_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    *,
    repa_feat: Optional[torch.Tensor] = None,
    repa_target: Optional[torch.Tensor] = None,
    keep_idx: Optional[torch.Tensor] = None,
    repa_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """计算 Improved MeanFlow + REPA 联合损失，原生兼容 Patch-Masking `keep_idx`。

    - 无掩码时：`v_pred` 与 `v_target` 为 `[B, C, H, W]`。
    - 有掩码时：`v_pred` 为 `[B, N_keep, C]`，`v_target` 可为 `[B, C, H, W]` 或 `[B, N, C]`，
      自动按 `keep_idx` 对齐切片后再算 MSE 与余弦语义对齐。
    """
    if keep_idx is not None:
        if v_target.dim() == 4:
            tgt_tok = v_target.flatten(2).transpose(1, 2)
        else:
            tgt_tok = v_target
        ch = tgt_tok.shape[-1]
        tgt_v = torch.gather(tgt_tok, 1, keep_idx.unsqueeze(-1).expand(-1, -1, ch))
    else:
        tgt_v = v_target

    loss_fm = F.mse_loss(v_pred, tgt_v)
    loss_repa = v_pred.new_zeros(())
    if repa_feat is not None and repa_target is not None and repa_weight > 0.0:
        if keep_idx is not None and repa_target.shape[1] != repa_feat.shape[1]:
            r_dim = repa_target.shape[-1]
            tgt_r = torch.gather(repa_target, 1, keep_idx.unsqueeze(-1).expand(-1, -1, r_dim))
        else:
            tgt_r = repa_target
        loss_repa = 1.0 - F.cosine_similarity(repa_feat, tgt_r, dim=-1).mean()

    total = loss_fm + repa_weight * loss_repa
    metrics = {
        "loss_total": float(total.detach()),
        "loss_fm": float(loss_fm.detach()),
        "loss_repa": float(loss_repa.detach()),
    }
    return total, metrics
