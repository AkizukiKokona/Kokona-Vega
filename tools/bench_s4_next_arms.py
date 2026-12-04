"""S4-Next 8GB 显卡架构对照测试（真实 CUDA 前向+反向+优化器步）。

复用正式模块：
  1. KP-S Baseline（kp.models.dit.SingleStreamDiT）
  2. S4-Next（kp.models.dit_next.S4NextDiT + kp.train.s4_next_loss.meanflow_repa_loss）
  3. 压缩器 token 几何对照：DC-AE 32x (C=32) vs RAE 16x (C=768)

用法：
    python tools/bench_s4_next_arms.py
    python tools/bench_s4_next_arms.py --dcae-ckpt <path/to/dc_ae_f32c32_sana_1.0.safetensors>
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from kp.config import DIT_S, S4NextCfg  # noqa: E402
from kp.models.common import sincos_2d  # noqa: E402
from kp.models.dit import SingleStreamDiT  # noqa: E402
from kp.models.dit_next import S4NextDiT  # noqa: E402
from kp.train.s4_next_loss import meanflow_repa_loss  # noqa: E402


def _unfreeze_baseline(model: SingleStreamDiT) -> None:
    for mod in model.modules():
        for attr in ("weight", "bias"):
            buf = getattr(mod, "_buffers", {}).get(attr)
            if buf is not None:
                mod._buffers.pop(attr)
                mod.register_parameter(attr, nn.Parameter(buf.detach().clone()))
    for p in model.parameters():
        p.requires_grad_(True)


def _make_optimizer(params):
    try:
        import bitsandbytes as bnb  # type: ignore
        return bnb.optim.AdamW8bit(params, lr=1e-4), "AdamW8bit"
    except Exception:  # noqa: BLE001
        return torch.optim.AdamW(params, lr=1e-4), "AdamW(fp32)"


def _run_baseline_arm(name: str, img_size: int, spatial: int, latent_ch: int,
                      batch: int, warmup: int, steps: int,
                      grad_ckpt: bool) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    grid = img_size // spatial
    tokens = grid * grid
    model = SingleStreamDiT(DIT_S, latent_ch=latent_ch, text_dim=1152).cuda().to(torch.bfloat16)
    _unfreeze_baseline(model)
    n_params = sum(p.numel() for p in model.parameters())
    opt, opt_name = _make_optimizer(model.parameters())

    x = torch.randn(batch, latent_ch, grid, grid, device="cuda", dtype=torch.bfloat16)
    t = torch.rand(batch, device="cuda", dtype=torch.bfloat16)
    txt = torch.randn(batch, 32, 1152, device="cuda", dtype=torch.bfloat16)

    def _step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if not grad_ckpt:
                v = model(x, t, text_ctx=txt)
            else:
                B, C, H, W = x.shape
                h = model.patch_embed(x.flatten(2).transpose(1, 2))
                h = h + sincos_2d(H, W, model.cfg.dim).to(device=h.device, dtype=h.dtype)
                c = model.t_embed(t)
                txt_h = model.text_router(txt)
                for blk in model.blocks:
                    h, txt_h = checkpoint(blk, h, txt_h, c, None, use_reentrant=False)
                mod = model.final_adaLN(c)
                sc, sh = mod.chunk(2, dim=-1)
                h = model.final_norm(h) * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)
                v = model.out_proj(h).transpose(1, 2).reshape(B, C, H, W)
            loss = F.mse_loss(v, x)
        loss.backward()
        opt.step()

    try:
        for _ in range(warmup):
            _step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            _step()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / steps
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        res = {
            "arm": name, "status": "OK", "params_M": round(n_params / 1e6, 1),
            "img_size": img_size, "tokens": tokens, "latent_ch": latent_ch,
            "mask_ratio": 0.0, "grad_ckpt": grad_ckpt, "opt": opt_name,
            "peak_vram_gb": round(peak_gb, 2), "step_ms": round(dt_ms, 1),
        }
    except torch.OutOfMemoryError:
        res = {
            "arm": name, "status": "OOM", "params_M": round(n_params / 1e6, 1),
            "img_size": img_size, "tokens": tokens, "latent_ch": latent_ch,
            "mask_ratio": 0.0, "grad_ckpt": grad_ckpt, "opt": opt_name,
            "peak_vram_gb": None, "step_ms": None,
        }
    finally:
        del model, opt, x, t, txt
        gc.collect()
        torch.cuda.empty_cache()
    return res


def _run_s4next_arm(name: str, img_size: int, spatial: int, latent_ch: int,
                    mask_ratio: float, batch: int, warmup: int, steps: int,
                    grad_ckpt: bool) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    grid = img_size // spatial
    tokens = grid * grid
    cfg = S4NextCfg(dim=1152, layers=24, heads=16, latent_ch=latent_ch)
    model = S4NextDiT(cfg, text_dim=1152, trainable=True).cuda().to(torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    opt, opt_name = _make_optimizer(model.parameters())

    x = torch.randn(batch, latent_ch, grid, grid, device="cuda", dtype=torch.bfloat16)
    dino_target = torch.randn(batch, tokens, cfg.repa_dim, device="cuda", dtype=torch.bfloat16)
    t = torch.rand(batch, device="cuda", dtype=torch.bfloat16)
    r = torch.rand(batch, device="cuda", dtype=torch.bfloat16)
    cfg_t = torch.full((batch,), 7.5, device="cuda", dtype=torch.bfloat16)
    txt = torch.randn(batch, 32, 1152, device="cuda", dtype=torch.bfloat16)

    def _step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred, repa_feat, keep_idx = model(
                x, t, r=r, cfg_scale=cfg_t, text_ctx=txt,
                mask_ratio=mask_ratio, return_repa=True, grad_ckpt=grad_ckpt,
            )
            loss, _ = meanflow_repa_loss(
                v_pred, x, repa_feat=repa_feat, repa_target=dino_target, keep_idx=keep_idx,
            )
        loss.backward()
        opt.step()

    try:
        for _ in range(warmup):
            _step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            _step()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / steps
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        eff_tok = tokens if mask_ratio == 0 else max(4, (int(round(tokens * (1.0 - mask_ratio))) // 4) * 4)
        res = {
            "arm": name, "status": "OK", "params_M": round(n_params / 1e6, 1),
            "img_size": img_size, "tokens": eff_tok, "latent_ch": latent_ch,
            "mask_ratio": mask_ratio, "grad_ckpt": grad_ckpt, "opt": opt_name,
            "peak_vram_gb": round(peak_gb, 2), "step_ms": round(dt_ms, 1),
        }
    except torch.OutOfMemoryError:
        res = {
            "arm": name, "status": "OOM", "params_M": round(n_params / 1e6, 1),
            "img_size": img_size, "tokens": tokens, "latent_ch": latent_ch,
            "mask_ratio": mask_ratio, "grad_ckpt": grad_ckpt, "opt": opt_name,
            "peak_vram_gb": None, "step_ms": None,
        }
    finally:
        del model, opt, x, dino_target, t, r, cfg_t, txt
        gc.collect()
        torch.cuda.empty_cache()
    return res


def _bench_dcae_real(dcae_ckpt: Optional[str]) -> Optional[Dict[str, Any]]:
    if not dcae_ckpt:
        return None
    ckpt_path = Path(dcae_ckpt)
    if not ckpt_path.exists():
        return {"status": "SKIP", "reason": f"未找到权重: {dcae_ckpt}"}
    try:
        kp_root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(kp_root / "vendor" / "efficientvit"))
        from efficientvit.models.efficientvit.dc_ae import DCAE, dc_ae_f32c32  # type: ignore
        from safetensors.torch import load_file  # type: ignore
        from PIL import Image
        import numpy as np

        imgs = sorted((kp_root / "data" / "characters" / "kokona").rglob("*.png"))
        if not imgs:
            return {"status": "SKIP", "reason": "data/characters/kokona 无测试图"}

        cfg = dc_ae_f32c32("dc-ae-f32c32-sana-1.0", None)
        vae = DCAE(cfg).eval().cuda().to(torch.bfloat16)
        sd = load_file(str(ckpt_path))
        vae.load_state_dict(sd, strict=False)

        out_rows = []
        for sz in (512, 1024):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            im = Image.open(imgs[0]).convert("RGB").resize((sz, sz), Image.LANCZOS)
            arr = torch.from_numpy(np.asarray(im, dtype="uint8").copy()).cuda().to(torch.bfloat16)
            x = arr.permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
            t0 = time.perf_counter()
            with torch.no_grad():
                z = vae.encode(x)
                rec = vae.decode(z)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            out_rows.append({
                "img_size": sz, "latent_shape": list(z.shape),
                "rec_l1": round(float(F.l1_loss(rec, x)), 4),
                "peak_vram_gb": round(peak_gb, 2), "enc_dec_ms": round(dt_ms, 1),
            })
        del vae
        gc.collect()
        torch.cuda.empty_cache()
        return {"status": "OK", "image": imgs[0].name, "results": out_rows}
    except Exception as e:  # noqa: BLE001
        return {"status": "ERROR", "reason": f"{type(e).__name__}: {str(e)[:160]}"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="S4-Next 8GB 显卡架构对照测试")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--dcae-ckpt", default=None, help="可选：dc_ae_f32c32_sana_1.0.safetensors 路径")
    ap.add_argument("--out", default="out/bench_s4_next_arms.json")
    a = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("⛔ 需要 CUDA GPU 才能运行本基准")
        return 1

    gpu_name = torch.cuda.get_device_name(0)
    total_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"=== S4-Next 8GB 架构对照实测 | GPU: {gpu_name} ({total_gb} GB) | bs={a.batch} ===")

    matrix = [
        ("baseline", "KP-S Baseline (512², DC-AE32x)", 512, 32, 32, 0.0, False),
        ("baseline", "KP-S Baseline (512², DC-AE32x, ckpt)", 512, 32, 32, 0.0, True),
        ("baseline", "KP-S Baseline (1024², DC-AE32x, ckpt)", 1024, 32, 32, 0.0, True),
        ("s4next", "S4-Next (512², DC-AE32x, mask=0%)", 512, 32, 32, 0.0, False),
        ("s4next", "S4-Next (512², DC-AE32x, mask=75%)", 512, 32, 32, 0.75, False),
        ("s4next", "S4-Next (1024², DC-AE32x, mask=0%, ckpt)", 1024, 32, 32, 0.0, True),
        ("s4next", "S4-Next (1024², DC-AE32x, mask=75%)", 1024, 32, 32, 0.75, False),
        ("s4next", "S4-Next (512², RAE16x, mask=0%, ckpt)", 512, 16, 768, 0.0, True),
        ("s4next", "S4-Next (512², RAE16x, mask=75%)", 512, 16, 768, 0.75, False),
        ("s4next", "S4-Next (1024², RAE16x, mask=0%, ckpt)", 1024, 16, 768, 0.0, True),
        ("s4next", "S4-Next (1024², RAE16x, mask=75%, ckpt)", 1024, 16, 768, 0.75, True),
    ]

    results: List[Dict[str, Any]] = []
    for kind, label, sz, sp, ch, mr, ck in matrix:
        if kind == "baseline":
            r = _run_baseline_arm(label, sz, sp, ch, a.batch, a.warmup, a.steps, ck)
        else:
            r = _run_s4next_arm(label, sz, sp, ch, mr, a.batch, a.warmup, a.steps, ck)
        results.append(r)
        vram_s = f"{r['peak_vram_gb']:.2f} GB" if r["peak_vram_gb"] is not None else "OOM"
        ms_s = f"{r['step_ms']:.1f} ms" if r["step_ms"] is not None else "-"
        print(f"  [{r['status']:3s}] {label:<42s} | {r['params_M']:5.1f}M | tok={r['tokens']:4d} | {vram_s:>8s} | {ms_s:>8s}")

    dcae_res = _bench_dcae_real(a.dcae_ckpt)
    if dcae_res:
        print(f"\n[DC-AE 真实编解码] status={dcae_res.get('status')}")
        if dcae_res.get("status") == "OK":
            for row in dcae_res["results"]:
                print(f"  {row['img_size']}² -> {row['latent_shape']} | L1={row['rec_l1']} | {row['peak_vram_gb']} GB | {row['enc_dec_ms']} ms")
        else:
            print(f"  {dcae_res.get('reason')}")

    payload = {
        "gpu": gpu_name,
        "total_vram_gb": total_gb,
        "batch_size": a.batch,
        "steps": a.steps,
        "note": "低功耗静音档下的相对对比（同一台机器同工况）",
        "arms": results,
        "dcae_real": dcae_res,
    }
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已落盘：{out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
