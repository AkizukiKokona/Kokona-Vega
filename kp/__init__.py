"""Kokona-Vega（原 KokonaPolaris-S4）· 轻量高性能文生图参考实现

仓库：https://github.com/AkizukiKokona/Kokona-Vega
设计稿见 `design/KokonaPolaris_*.md`（当前处于预发布阶段，首个正式发布为 1.0）。

分层：
    kp.latent      32ch latent 切分与打包工具（2026-10-05 起对齐 DC-AE f32c32，32× 压缩）
    kp.models      单流 DiT 主干（DiT-Air + EDiT / Improved MeanFlow 演进路线）
                     + TextTower（290.4M 多语言，自 Qwen3.5-4B-Base 蒸馏）
    kp.capability  能力总线（∥-Pack / Δ-Pack / 擦除算子 E / 门控 bit-exact）
    kp.character   角色卡数据对象 + Character Fitter
    kp.sample      Rectified Flow 采样器 + 分辨率 Matryoshka

硬约束（不可动摇）：
    1. NVFP4 原生（SM120 兼容）
    2. 低显存优先（8GB 单卡，显存第一因是 token 数）
    3. 弃用 UNet
    4. 能力包全关时必须与裸模型 bit-exact

自检：`python -m kp.selftest`（纯 CPU 离线可跑；含 models/ 时跑全量资产检查）
"""
from __future__ import annotations

from . import config  # noqa: F401
from .config import LATENT, DIT_S, DIT_M, QUANT, CAP, RUNTIME  # noqa: F401

__version__ = "0.2.0-skeleton"

__all__ = ["config", "LATENT", "DIT_S", "DIT_M", "QUANT", "CAP", "RUNTIME",
           "__version__"]


def __getattr__(name):  # 懒加载重子模块，避免 `import kp` 就拉起 torch 全栈
    if name in {"latent", "models", "capability", "character", "sample"}:
        import importlib
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
