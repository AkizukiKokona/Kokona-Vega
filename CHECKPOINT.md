# 📍 Kokona-Vega 项目检查点（CHECKPOINT）

> 更新时间 **2026-12-04** · 分支 `main` · 远端 `https://github.com/AkizukiKokona/Kokona-Vega`
> *当前处于预发布开发阶段（内部暂不标版本号，首个正式发布为 1.0）。*

---

## 0. 三十秒版

| 问 | 答 |
|---|---|
| 现在到哪了？ | **Kokona-Vega 主干已成型**（`kp/models/dit_next.py`：2D RoPE + SwiGLU Mix-FFN + 原生 `ref_x` + `text_mask` + REPA + MeanFlow），自检 **153 项** |
| 出图了吗？ | ✅ **已出首图**（10-05 自训 DiT 35.1M/600 步 + DC-AE）；10-06 提示敏感性拉到 42% |
| 最大瓶颈？ | 🔴 **训练量与配方定标**（8GB 单卡从零训）；文本学生塔（290.4M）待蒸馏 |
| 新架构路线？ | **DC-AE+REPA vs RAE 对照** → **DiT-Air + EDiT + Patch-Masking** → **Improved MeanFlow** |
| 代码规模？ | `kp/` 79 文件 / ~19.5K 行 / `tools/` 62 个 |

**整体** `██████████░░░░░░░░░░░░░░` **42%** —— 设计收敛 / 骨架完整 / **P1 刚开始**

---

## 1. 阶段路线

```
E 摆桌子 ✅ ──▶ G 验假设 ✅(大半) ──▶ P 造模型 ⬅️ 现在在这里
                                              │
                            ┌─────────────────┴─────────────────┐
                         P1 换 latent                        P2 换主干
                    训练器已就绪 ✅                        骨架已有，未训 ⏳
                    数据 11 真图 +176 增广 · 已下 75.1 MB 🔴
```

---

## 2. 验证门（**只认实测产物，没产物 = 未过**）

| 门 | 状态 | 条 | 含义 |
|---|---|---|---|
| **G0** | ✅ | `██████████` 100% | 环境（kokona / RTX 5050 / sm_120 / 20 SM） |
| **G1** | ✅ | `██████░░░░` 60% | NVFP4 QAD —— 快速判据过（`d_quant/d_ref` W4A8=0.535），**正式 FID 未做** |
| **G2** | ✅ | `████████░░` 80% | 通道分离 —— 真图全量 PASS（`verdict PASS`），⚠️ **判据有已知盲区** |
| **G3** | ✅ | `██████░░░░` 60% | Sigmoid 注意力 —— 装置建成；⚠️ **长提示收益未获支持** |
| **G3.5** | ✅ | `███████░░░` 70% | L1 条件轴 —— 真探针建成（含非空性守卫） |
| **G4** | ⛔ | `░░░░░░░░░░` 0% | Matryoshka —— 未做正式验收 |
| **G5** | ⛔ | `████░░░░░░` 40% | 角色卡 —— 管线通，⛔ **语义层是启发式占位** |
| **G6** | ⛔ | `░░░░░░░░░░` 0% | 预训练 —— 未做（需租云） |
| **G7** | ⛔ | `░░░░░░░░░░` 0% | 少步蒸馏 —— 未开始 |

---

## 3. 🔴 当前阻塞

| # | 阻塞 | 影响 | 状态 |
|---|---|---|---|
| 1 | **P1 数据**：真图 11 张 | 训不出可用 VAE | 已下 75.1 MB，待续传 |
| 2 | **多视角永久缺失**（用户明确） | G5 上限受限 | ✅ 已改走 InstantCharacter 单图路线，**前提实测通过**（边缘保留 0.9524） |
| 3 | **KP-M 参数量 1656.4M vs 标称 1.5B** | 发布体积 | 根因已定位（层数 28 vs 32），⏳ **等拍板** |
| 4 | **G6 需租云** | 出图最后一关 | ⏳ 未启动 |

---

## 4. 📌 硬约束（用户定，**设计前提**）

1. **调试机 = kokona**（RTX 5050 Laptop / sm_120 / 20 SM）⇒ GPU 数字**绑定机器名**，不可回写 viim 基线。
2. **多视角图绝对补不齐** ⇒ 已改走 InstantCharacter 三阶段退化路径（见设计稿 v1.17）。
3. ⛔ **网络必须走代理**；`huggingface.co` 时通时断 ⇒ **一律用 `hf-mirror.com`**。

---

## 5. ⭐ 三条被实测推翻/修正的结论（留档）

1. **M3「Latent 解耦」在真图上不成立** —— `cross_r2=0.988`；且**训练越强越冗余**（0.47→0.99，`mi_penalty` 11×）⇒ 重建目标不会逼出通道分工。
2. **3:1 立论 L310 被推翻** —— Sigmoid 摊薄**不轻反重**（α 0.88-1.00 vs softmax 0.16-0.89）；成立的只有量化友好性（L311，离群值低 2.85×）。
3. **「loss 反弹 = 过拟合」是误判** —— 实为随机 batch 采样噪声；加固定评估集后曲线**单调下降**（0.4380 → 0.1644）。

---

## 6. 快速上手

```bash
cd D:\model
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe -m kp.selftest                      # 必须全绿
.venv\Scripts\python.exe -m kp.arch_report                   # 架构速览
.venv\Scripts\python.exe tools\portable_paths.py --verify    # 必须 0
.venv\Scripts\python.exe -m kp.tools_readme_progress --write --sync-readme --sync-checkpoint

# P1 训 VAE（⚠️ 指父目录；images/ 只有 2 张）
.venv\Scripts\python.exe -m kp.train.vae_pretrain \
    --image-dir data/characters/kokona --size 128 --steps 200 --out out/vae/a.pt
```
