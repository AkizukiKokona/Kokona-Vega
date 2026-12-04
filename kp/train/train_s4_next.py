"""S4-Next 真实数据训练器（支持留出验证集、EMA、Cosine LR、断点续训与未见提示探针）。

使用已预编码的 DC-AE 32× latent 与 Qwen3.5-4B-Base 文本 embedding，
在 8GB 显卡上训练 `S4NextDiT`（DiT-Air + EDiT + Patch-Masking + Improved MeanFlow）。
embedding 常驻 CPU fp16、仅按 batch 搬运到 GPU，支持万级以上样本不爆显存。

用法：
    python -m kp.train.train_s4_next \
        --latents <path/to/_latents_256_n8000.pt> \
        --text-emb <path/to/entags_8000.pt> \
        --dim 512 --layers 16 --heads 8 --steps 5000 --batch 32 \
        --val-split 200 --ckpt-every 1000 \
        --out out/s4_next/dan8k_d512L16_s5000.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from ..config import S4NextCfg
from ..models.dit_next import S4NextDiT
from .s4_next_loss import meanflow_repa_loss


def _make_optimizer(model: S4NextDiT, lr: float, text_lr_mult: float, wd: float):
    """分组学习率：文本投影与 cross-attn 用更高学习率（复用 10-06 实测教训）。"""
    text_params, base_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "text_proj" in name or "cross_attn" in name:
            text_params.append(p)
        else:
            base_params.append(p)
    groups = [
        {"params": base_params, "lr": lr, "weight_decay": wd},
        {"params": text_params, "lr": lr * text_lr_mult, "weight_decay": wd},
    ]
    try:
        import bitsandbytes as bnb  # type: ignore
        return bnb.optim.AdamW8bit(groups), "AdamW8bit"
    except Exception:  # noqa: BLE001
        return torch.optim.AdamW(groups), "AdamW(fp32)"


def _lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.05) -> float:
    if step <= warmup:
        return max(1e-3, step / max(1, warmup))
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def _atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def _update_ema(ema_model: S4NextDiT, model: S4NextDiT, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def _eval_val_loss(
    model: S4NextDiT,
    val_lat: torch.Tensor,
    val_emb: torch.Tensor,
    batch: int,
    dev: torch.device,
) -> float:
    """在固定留出验证集上测确定性 Rectified Flow 验证损失。"""
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(2026)
    n = val_lat.shape[0]
    losses = []
    for i in range(0, n, batch):
        x0 = val_lat[i:i + batch].to(dev, dtype=torch.float32)
        ctx = val_emb[i:i + batch].to(dev, dtype=torch.float32)
        bs = x0.shape[0]
        t = torch.sigmoid(torch.randn((bs,), generator=g)).to(dev)
        eps = torch.randn(x0.shape, generator=g).to(dev)
        x_t = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * eps
        v_tgt = eps - x0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            v_pred, _, _ = model(x_t, t, r=t, cfg_scale=torch.full((bs,), 5.0, device=dev), text_ctx=ctx)
            loss, _ = meanflow_repa_loss(v_pred, v_tgt, repa_weight=0.0)
        losses.append(float(loss))
    model.train()
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def _sample_euler(
    model: S4NextDiT,
    noise: torch.Tensor,
    text_ctx: torch.Tensor,
    steps: int = 8,
    cfg: float = 5.0,
) -> torch.Tensor:
    dev = noise.device
    B = noise.shape[0]
    x = noise.clone()
    null_ctx = torch.zeros_like(text_ctx)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    cfg_t = torch.full((B,), cfg, device=dev)
    for i in range(steps):
        t_cur = torch.full((B,), float(ts[i]), device=dev)
        r_nxt = torch.full((B,), float(ts[i + 1]), device=dev)
        dt = float(ts[i] - ts[i + 1])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            v_cond, _, _ = model(x, t_cur, r=r_nxt, cfg_scale=cfg_t, text_ctx=text_ctx)
            if cfg > 1.0:
                v_uncond, _, _ = model(
                    x, t_cur, r=r_nxt, cfg_scale=torch.ones_like(cfg_t), text_ctx=null_ctx,
                )
                v = v_uncond + cfg * (v_cond - v_uncond)
            else:
                v = v_cond
        x = x - dt * v.float()
    return x


@torch.no_grad()
def _probe_prompt_sensitivity(
    model: S4NextDiT,
    lat_shape: Sequence[int],
    embs: torch.Tensor,
    steps: int = 8,
    cfg: float = 5.0,
    n_prompts: int = 8,
    n_seeds: int = 4,
) -> Dict[str, float]:
    """定量探针：跨提示输出差异 / 同提示换种子基线（判据 >= 30%）。"""
    model.eval()
    dev = next(model.parameters()).device
    C, H, W = int(lat_shape[0]), int(lat_shape[1]), int(lat_shape[2])
    n_p = min(n_prompts, embs.shape[0])
    ctx = embs[:n_p].to(dev, dtype=torch.float32)

    outs = []
    for s in range(n_seeds):
        g = torch.Generator(device=dev).manual_seed(1000 + s)
        z1 = torch.randn((1, C, H, W), generator=g, device=dev).expand(n_p, -1, -1, -1).contiguous()
        outs.append(_sample_euler(model, z1, ctx, steps=steps, cfg=cfg))
    grid = torch.stack(outs, dim=0)

    sig_list = [
        float((grid[s, i] - grid[s, j]).pow(2).mean().sqrt())
        for s in range(n_seeds) for i in range(n_p) for j in range(i + 1, n_p)
    ]
    base_list = [
        float((grid[i, p] - grid[j, p]).pow(2).mean().sqrt())
        for p in range(n_p) for i in range(n_seeds) for j in range(i + 1, n_seeds)
    ]
    sig = sum(sig_list) / max(1, len(sig_list))
    base = sum(base_list) / max(1, len(base_list))
    ratio = sig / max(base, 1e-8)
    return {
        "steps": steps, "cfg": cfg,
        "signal_l2": round(sig, 4), "baseline_l2": round(base, 4),
        "sensitivity_ratio": round(ratio, 4), "passed_30pct_gate": ratio >= 0.30,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="S4-Next 真实数据训练器")
    ap.add_argument("--latents", required=True, help="预编码 DC-AE latent .pt 路径")
    ap.add_argument("--text-emb", required=True, help="预编码 Qwen3.5 教师 embedding .pt 路径")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--text-lr-mult", type=float, default=5.0)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--p-drop", type=float, default=0.1, help="CFG dropout 概率")
    ap.add_argument("--mask-ratio", type=float, default=0.0, help="Patch-Masking 比例")
    ap.add_argument("--meanflow-prob", type=float, default=0.5, help="采样 r<t 区间步的概率")
    ap.add_argument("--val-split", type=int, default=200, help="末尾留出作为验证集的样本数")
    ap.add_argument("--extra-latents", default=None, help="可选：额外画风融合 latent .pt")
    ap.add_argument("--extra-text-emb", default=None, help="可选：额外画风融合文本 embedding .pt")
    ap.add_argument("--extra-repeat", type=int, default=1, help="额外画风数据在训练池中的过采样倍数")
    ap.add_argument("--repa-feats", default=None, help="可选：REPA 视觉老师特征 .pt")
    ap.add_argument("--extra-repa-feats", default=None, help="可选：额外画风融合 REPA 特征 .pt")
    ap.add_argument("--extra-val-holdout", type=int, default=40, help="额外画风集末尾留出不入训的数量")
    ap.add_argument("--repa-weight", type=float, default=0.5, help="REPA 语义对齐损失权重")
    ap.add_argument("--const-lr", action="store_true", help="预热后保持恒定学习率（不做余弦衰减）")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--resume", default=None, help="可选：从已有检查点续训")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="out/s4_next/dan8k_d512L16_s5000.pt")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lat_obj = torch.load(a.latents, weights_only=False)
    txt_obj = torch.load(a.text_emb, weights_only=False)
    latents = lat_obj["z"] if isinstance(lat_obj, dict) else lat_obj
    embs = txt_obj["emb"] if isinstance(txt_obj, dict) else txt_obj  # 保留 CPU fp16 省内存
    masks = txt_obj.get("mask") if isinstance(txt_obj, dict) else None

    n = min(latents.shape[0], embs.shape[0])
    latents, embs = latents[:n], embs[:n]
    if masks is not None:
        masks = masks[:n]
    val_n = min(a.val_split, n // 5) if a.val_split > 0 else 0
    tr_n = n - val_n
    tr_lat, val_lat = latents[:tr_n], (latents[tr_n:] if val_n > 0 else latents[:min(32, n)])
    tr_emb, val_emb = embs[:tr_n], (embs[tr_n:] if val_n > 0 else embs[:min(32, n)])
    tr_mask = masks[:tr_n] if masks is not None else None

    tr_repa = None
    repa_dim = 768
    if a.repa_feats and Path(a.repa_feats).exists():
        rp_obj = torch.load(a.repa_feats, weights_only=False)
        rp_all = rp_obj["feats"] if isinstance(rp_obj, dict) else rp_obj
        tr_repa = rp_all[:tr_n]
        repa_dim = int(tr_repa.shape[-1])
        print(f"  [REPA] 已加载视觉老师特征 {tuple(tr_repa.shape)} (w={a.repa_weight})", flush=True)

    if a.extra_latents and a.extra_text_emb:
        ex_lat_o = torch.load(a.extra_latents, weights_only=False)
        ex_txt_o = torch.load(a.extra_text_emb, weights_only=False)
        ex_lat = ex_lat_o["z"] if isinstance(ex_lat_o, dict) else ex_lat_o
        ex_emb = ex_txt_o["emb"] if isinstance(ex_txt_o, dict) else ex_txt_o
        ex_mask = ex_txt_o.get("mask") if isinstance(ex_txt_o, dict) else None
        ex_n = min(ex_lat.shape[0], ex_emb.shape[0])
        hold = min(a.extra_val_holdout, ex_n // 5)
        ex_use = max(1, ex_n - hold)
        rep = max(1, a.extra_repeat)
        tr_lat = torch.cat([tr_lat.to(torch.float16)] + [ex_lat[:ex_use].to(torch.float16)] * rep, dim=0)
        tr_emb = torch.cat([tr_emb.to(torch.float16)] + [ex_emb[:ex_use].to(torch.float16)] * rep, dim=0)
        if tr_mask is not None:
            em_use = ex_mask[:ex_use].bool() if ex_mask is not None else torch.ones((ex_use, tr_emb.shape[1]), dtype=torch.bool)
            tr_mask = torch.cat([tr_mask.bool()] + [em_use] * rep, dim=0)
        if tr_repa is not None and a.extra_repa_feats and Path(a.extra_repa_feats).exists():
            ex_rp_o = torch.load(a.extra_repa_feats, weights_only=False)
            ex_rp = ex_rp_o["feats"] if isinstance(ex_rp_o, dict) else ex_rp_o
            tr_repa = torch.cat([tr_repa.to(torch.float16)] + [ex_rp[:ex_use].to(torch.float16)] * rep, dim=0)
        tr_n = int(tr_lat.shape[0])
        print(f"  [融合] 已混入额外画风 {ex_use}×{rep} 条 -> 总训练池 {tr_n} 条", flush=True)

    latent_ch = int(latents.shape[1])
    text_dim = int(embs.shape[-1])
    cfg = S4NextCfg(
        dim=a.dim, layers=a.layers, heads=a.heads,
        latent_ch=latent_ch, repa_layer=max(1, a.layers // 3), repa_dim=repa_dim,
    )
    model = S4NextDiT(cfg, text_dim=text_dim, trainable=True).to(dev)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    opt, opt_name = _make_optimizer(model, a.lr, a.text_lr_mult, a.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]

    start_step = 0
    if a.resume and Path(a.resume).exists():
        ck = torch.load(a.resume, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "ema_state_dict" in ck:
            ema_model.load_state_dict(ck["ema_state_dict"])
        start_step = int(ck.get("step", 0))
        print(f"已从检查点续训：{a.resume} (step={start_step})")

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    out_p = Path(a.out)
    print(
        f"=== S4-Next 实训 | train={tr_n} val={val_n} lat={tuple(latents.shape[1:])} "
        f"emb={tuple(embs.shape[1:])} | {n_params/1e6:.2f}M | {opt_name} | bs={a.batch} ===",
        flush=True,
    )

    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()
    running_loss = 0.0
    running_n = 0

    model.train()
    for step in range(start_step + 1, a.steps + 1):
        mult = (min(1.0, step / max(1, a.warmup)) if a.const_lr else _lr_mult(step, a.warmup, a.steps))
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        idx = torch.randint(0, tr_n, (a.batch,))
        x0 = tr_lat[idx].to(dev, dtype=torch.float32, non_blocking=True)
        ctx = tr_emb[idx].to(dev, dtype=torch.float32, non_blocking=True)
        ctx_mask = tr_mask[idx].to(dev, non_blocking=True) if tr_mask is not None else None
        rp_tgt = tr_repa[idx].to(dev, dtype=torch.float32, non_blocking=True) if tr_repa is not None else None

        if a.p_drop > 0.0:
            drop = torch.rand(a.batch, device=dev) < a.p_drop
            ctx[drop] = 0.0
            if ctx_mask is not None:
                ctx_mask[drop] = False

        t = torch.sigmoid(torch.randn(a.batch, device=dev))
        r = t.clone()
        if a.meanflow_prob > 0.0:
            mf_mask = torch.rand(a.batch, device=dev) < a.meanflow_prob
            r = torch.where(mf_mask, torch.rand(a.batch, device=dev) * t, t)
        cfg_scale = torch.where(
            (ctx.abs().sum(dim=(1, 2)) > 0),
            torch.full((a.batch,), 5.0, device=dev),
            torch.ones(a.batch, device=dev),
        )

        eps = torch.randn_like(x0)
        x_t = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * eps
        v_target = eps - x0

        opt.zero_grad(set_to_none=True)
        use_repa = (rp_tgt is not None and a.repa_weight > 0.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            v_pred, repa_feat, keep_idx = model(
                x_t, t, r=r, cfg_scale=cfg_scale, text_ctx=ctx, text_mask=ctx_mask,
                mask_ratio=a.mask_ratio, return_repa=use_repa,
            )
            loss, _ = meanflow_repa_loss(
                v_pred, v_target, repa_feat=repa_feat, repa_target=rp_tgt,
                keep_idx=keep_idx, repa_weight=(a.repa_weight if use_repa else 0.0),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        _update_ema(ema_model, model, a.ema_decay)

        running_loss += float(loss.detach())
        running_n += 1

        if step == 1 or step % a.eval_every == 0 or step == a.steps:
            avg_tr = running_loss / max(1, running_n)
            running_loss, running_n = 0.0, 0
            val_loss = _eval_val_loss(ema_model, val_lat, val_emb, a.batch, dev)
            elapsed = time.perf_counter() - t0
            history.append({
                "step": step, "train_loss": round(avg_tr, 5),
                "val_loss_ema": round(val_loss, 5), "lr_mult": round(mult, 4),
                "elapsed_s": round(elapsed, 1),
            })
            print(
                f"  step {step:5d}/{a.steps} | train={avg_tr:.5f} | val_ema={val_loss:.5f} "
                f"| lr×{mult:.3f} | {elapsed:.1f}s",
                flush=True,
            )

        if a.ckpt_every > 0 and step % a.ckpt_every == 0 and step < a.steps:
            ck_p = out_p.with_name(f"{out_p.stem}_s{step}.pt")
            _atomic_save({
                "cfg": cfg, "step": step,
                "state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
            }, ck_p)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if dev.type == "cuda" else 0.0

    # 用 EMA 权重在未见验证提示词上做 4 步 / 8 步敏感性探针
    probe_4 = _probe_prompt_sensitivity(ema_model, latents.shape[1:], val_emb, steps=4, cfg=5.0)
    probe_8 = _probe_prompt_sensitivity(ema_model, latents.shape[1:], val_emb, steps=8, cfg=5.0)
    print(
        f"  [未见提示探针 4步 cfg=5] 敏感性={probe_4['sensitivity_ratio']*100:.1f}% "
        f"(过线≥30%: {probe_4['passed_30pct_gate']})",
        flush=True,
    )
    print(
        f"  [未见提示探针 8步 cfg=5] 敏感性={probe_8['sensitivity_ratio']*100:.1f}% "
        f"(过线≥30%: {probe_8['passed_30pct_gate']})",
        flush=True,
    )
    print(
        f"  [汇总] 用时 {total_s:.1f}s ({total_s*1000/max(1, a.steps - start_step):.1f} ms/step) "
        f"| 峰值显存 {peak_gb:.2f} GB",
        flush=True,
    )

    _atomic_save({
        "cfg": cfg, "step": a.steps,
        "state_dict": model.state_dict(),
        "ema_state_dict": ema_model.state_dict(),
    }, out_p)

    report = {
        "params_M": round(n_params / 1e6, 2),
        "train_samples": tr_n, "val_samples": val_n,
        "steps": a.steps, "batch": a.batch, "opt": opt_name,
        "total_s": round(total_s, 1),
        "ms_per_step": round(total_s * 1000.0 / max(1, a.steps - start_step), 1),
        "peak_vram_gb": round(peak_gb, 2),
        "history": history,
        "val_probe_4step": probe_4,
        "val_probe_8step": probe_8,
    }
    json_p = out_p.with_suffix(".json")
    json_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  产物已落盘：{out_p} & {json_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
