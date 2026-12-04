# Kokona-Vega

> **织女星（Vega）**——北天极亮星之一，寓意 **「小参数，大力量」**。  
> 不靠堆砌百亿参数，专注在消费级 **8GB 显卡**上实现轻巧、高速、高质量的本地二次元文生图体验。

> 🚧 **施工中**：当前处于预发布开发阶段，首个正式发布版本为 `1.0`。

---

## 核心特性

- **原生中文长提示词**：基于现代多语言 LLM 文本塔（自 Qwen3.5 / Qwen4 路线蒸馏），支持 **70% 中文自然语言长句 + 30% 英文标签兼容** 与 `text_mask` 精确掩码，彻底告别 77-token 截断。
- **角色卡 Lite（精准参考）**：主干内置零新增参数的原生参考图拼接通路（`ref_x`），无需额外训练即可直接传入参考图并结合中文描述生成一致的角色与画风；并与完整角色卡互补。
- **为 8GB 消费卡而生**：
  - **32× 高压缩隐空间**（DC-AE f32c32）：`512²` 仅 256 token，`1024²` 仅 1024 token，大幅降低显存与算力开销。
  - **DiT-Air 共享调制**：跨层共享 9d adaLN 投影权重，相比常规逐层独立 adaLN 显著瘦身。
  - **EDiT 混搭注意力 + 2D RoPE**：图像内部轻量注意力（高分辨率自动启用 2D 2×2 空间压缩）+ 图文标准点积交叉注意力，原生支持竖图/横图任意长宽比。
  - **SwiGLU Mix-FFN**：在 FFN 中引入轻量 3×3 深度可分离卷积增强二次元局部线条与高频细节。
  - **NVFP4 量化友好**：面向 Blackwell SM120 NVFP4 原生与未来 INT4 等通用低比特量化体系，支持在 4-bit 冻结底模下低显存直接微调画风与角色卡（能力总线全关严格 bit-exact）。
- **高效训练与少步演进**：支持 `REPA` 视觉语义对齐加速收敛（推理导出时可通过 `strip_training_heads_()` 一键剥离）、`Patch-Masking` 与 `Rectified Flow / MeanFlow` 少步生成。

---

## 快速开始

```bash
git clone https://github.com/AkizukiKokona/Kokona-Vega.git
cd Kokona-Vega

# 1. 路径可移植性检查（应恒为 0）
python tools/portable_paths.py --verify

# 2. 纯 CPU 离线骨架自检（153 项不变量验证）
python -m kp.selftest
```

### 常用入口

| 命令 | 说明 |
|---|---|
| `python -m kp.selftest` | 运行 153 项不变量自检（纯 CPU） |
| `python -m kp.arch_report` | 查看模型结构、参数量与显存估算 |
| `python -m kp.train.train_s4_next` | 主干训练（支持留出验证集、EMA、REPA、多源画风融合与断点续训） |
| `python -m kp.train.sample_s4_next` | Euler / MeanFlow 采样与 DC-AE 出图解码（支持拼图与单张导出） |
| `python tools/prep_tag_512.py` | 标签图库抓取、512×512 DC-AE 预编码与文本特征缓存 |
| `python tools/extract_repa_dino.py` | 提取 DINOv2 空间特征供 REPA 对齐训练 |

---

## 仓库结构

```text
Kokona-Vega/
├── kp/
│   ├── config.py              # 全局配置与超参（S4NextCfg / QUANT / CAP 等）
│   ├── paths.py               # 跨机可移植路径解析
│   ├── selftest.py            # 153 项不变量自检
│   ├── models/
│   │   ├── dit_next.py        # Kokona-Vega 主干（DiT-Air + EDiT + 2D RoPE + Mix-FFN + ref_x）
│   │   ├── text_tower.py      # 多语言轻量文本塔
│   │   └── ...
│   ├── train/
│   │   ├── train_s4_next.py   # 训练器（EMA / Cosine LR / REPA / text_mask / 断点续训）
│   │   ├── sample_s4_next.py  # 采样与 DC-AE 解码器
│   │   └── s4_next_loss.py    # MeanFlow + REPA 联合损失
│   ├── capability/            # 可插拔能力总线与 NVFP4 旁路
│   ├── quant/                 # NVFP4 W4A8 模拟量化与对拍
│   └── character/             # 角色卡数据管线
├── tools/                     # 数据准备、REPA 特征提取、基准测试与环境体检脚本
├── design/                    # 架构设计方案
└── archive/                   # 早期历史归档（.tar.zst 压缩包）
```

---

## 开源协议

- 本仓库自有代码与设计文档归项目作者所有。
- 第三方验证组件（如 DC-AE、Qwen3.5-4B-Base、DINOv2）均遵循其各自的开源协议（Apache-2.0 等），不随本仓库直接分发权重。
