# 2026-12-03 · S4 旧版文档与已证伪路线归档

> **归档日期**：2026-12-03  
> **原因**：项目正式转向 **S4-Next** 架构路线（`DiT-Air + EDiT + REPA + Patch-Masking + Improved MeanFlow`），并将 2026-10 期间的旧版交接/审计快照与已被实测证伪的设计补充统一收拢至此目录，保持仓库根目录与 `design/` 清爽可信。

## 归档清单与替代去向

| 原文件 | 归档原因 | 当前替代文档 |
|---|---|---|
| `ONBOARDING.md` | 停留在 10-03（73 项自检 / 40ch / Qwen3-4B），已全面过期 | [README.md](../../README.md) |
| `HANDOFF.md` | 停留在 10-03 交接半成品状态，相关事项已收尾或清理 | [CHECKPOINT.md](../../CHECKPOINT.md) |
| `UPDATE_2026-10-05.md` | 10-05 阶段性 P1 HybridVAE 调优记录（该线已归档） | [CHECKPOINT.md](../../CHECKPOINT.md) |
| `AUDIT_2026-10-12.md` | 10-12 全项目只读审查报告（其中 P0-1/P0-2 及小缺陷已于 12-03 修复） | [CHECKPOINT.md](../../CHECKPOINT.md) |
| `design/KokonaPolaris_补充12_G2通道分离装置与判据.md` | 40ch 通道分离前提已被真图实测证伪（R²=0.9997） | [KokonaPolaris_架构设计方案.md](../../design/KokonaPolaris_架构设计方案.md)（v1.19） |
| `design/KokonaPolaris_补充13_P1验收门.md` | 自训 HybridVAE 线已归档，改用 DC-AE f32c32（后续对照 RAE） | [KokonaPolaris_架构设计方案.md](../../design/KokonaPolaris_架构设计方案.md)（v1.19） |

*注：`kp/models/dit.py` 与 `kp/models/vae.py` 保留原位作为 legacy 参考与 145 项基础设施自检基准；新主干实现位于 `kp/models/dit_next.py`。*
