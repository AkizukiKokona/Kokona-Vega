"""S4-Next 采样与 DC-AE 真实出图解码脚本（支持 4 / 8 / 20 步对比网格）。

用法：
    python -m kp.train.sample_s4_next \
        --ckpt out/s4_next/dan8k_d512L16_s5000.pt \
        --text-emb <path/to/entags_8000.pt> \
        --dcae-ckpt <path/to/dc_ae_f32c32_sana_1.0.safetensors> \
        --efficientvit-dir <path/to/vendor/efficientvit> \
        --steps 4 8 20 --out-dir out/s4_next/samples_d512L16
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image
import torch

from ..config import S4NextCfg
from ..models.dit_next import S4NextDiT


def _load_dcae(dcae_ckpt: str, efficientvit_dir: str, dev: torch.device):
    """用 MIT 原版 efficientvit 加载 DC-AE f32c32（防 diffusers 命名不兼容静默随机权重）。"""
    import types
    sys.path.insert(0, str(Path(efficientvit_dir).resolve()))
    try:
        import onnxsim  # noqa: F401
    except ImportError:
        # dc_ae 解码不走 ONNX 导出，避免 efficientvit.apps.utils.export 因缺 onnxsim 阻断导入
        m = types.ModuleType("onnxsim")
        m.simplify = None  # type: ignore[attr-defined]
        sys.modules["onnxsim"] = m
    from efficientvit.models.efficientvit.dc_ae import DCAE, dc_ae_f32c32  # type: ignore
    from safetensors.torch import load_file  # type: ignore

    cfg = dc_ae_f32c32("dc-ae-f32c32-sana-1.0", None)
    vae = DCAE(cfg)
    sd = load_file(dcae_ckpt)
    miss, unexp = vae.load_state_dict(sd, strict=False)
    if len(miss) > 10 or len(unexp) > 10:
        raise RuntimeError(f"DC-AE 权重未正确加载: missing={len(miss)}, unexp={len(unexp)}")
    return vae.eval().to(dev).float()


@torch.no_grad()
def _sample_euler(
    model: S4NextDiT,
    noise: torch.Tensor,
    text_ctx: torch.Tensor,
    steps: int,
    cfg: float,
    rf_mode: bool = False,
) -> torch.Tensor:
    dev = noise.device
    B = noise.shape[0]
    x = noise.clone()
    null_ctx = torch.zeros_like(text_ctx)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    cfg_t = torch.full((B,), cfg, device=dev)
    for i in range(steps):
        t_cur = torch.full((B,), float(ts[i]), device=dev)
        r_nxt = t_cur if rf_mode else torch.full((B,), float(ts[i + 1]), device=dev)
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


def _make_grid(imgs: List[Image.Image], rows: int, cols: int, pad: int = 6) -> Image.Image:
    w, h = imgs[0].size
    canvas = Image.new("RGB", (cols * w + (cols - 1) * pad, rows * h + (rows - 1) * pad), (18, 18, 22))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        canvas.paste(im, (c * (w + pad), r * (h + pad)))
    return canvas


def main(argv: Optional[Sequence[str]] = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="S4-Next 采样与 DC-AE 解码")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text-emb", required=True)
    ap.add_argument("--dcae-ckpt", required=True)
    ap.add_argument("--efficientvit-dir", required=True)
    ap.add_argument("--scale", type=float, default=0.41407)
    ap.add_argument("--steps", type=int, nargs="+", default=[4, 8, 20])
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--val-offset", type=int, default=-200, help="从验证集起始偏移取未见提示词")
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--latent-hw", type=int, default=8)
    ap.add_argument("--save-singles", action="store_true", help="同时保存单张独立 PNG")
    ap.add_argument("--rf-mode", action="store_true", help="纯 Rectified Flow 模式（r=t）")
    ap.add_argument("--out-dir", default="out/s4_next/samples")
    a = ap.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, weights_only=False)
    cfg: S4NextCfg = ck["cfg"]
    sd = ck.get("ema_state_dict") or ck["state_dict"]

    txt_obj = torch.load(a.text_emb, weights_only=False)
    embs = txt_obj["emb"] if isinstance(txt_obj, dict) else txt_obj
    texts = txt_obj.get("texts") or txt_obj.get("tags") or []

    n_total = embs.shape[0]
    start = max(0, n_total + a.val_offset) if a.val_offset < 0 else min(a.val_offset, max(0, n_total - a.n_prompts))
    end = min(n_total, start + a.n_prompts)
    sel_emb = embs[start:end].to(dev, dtype=torch.float32)
    sel_txt = [str(texts[i])[:120] for i in range(start, end)] if len(texts) >= end else []

    text_dim = int(sel_emb.shape[-1])
    model = S4NextDiT(cfg, text_dim=text_dim, trainable=True).to(dev)
    model.load_state_dict(sd)
    model.eval()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 先全部采样出 latents，再释放 DiT 换 DC-AE 解码（省 8GB 显存）
    sampled_latents = {}
    for st in a.steps:
        rows_z = []
        for s in range(a.n_seeds):
            g = torch.Generator(device=dev).manual_seed(2026 + s)
            z1 = torch.randn((1, cfg.latent_ch, a.latent_hw, a.latent_hw), generator=g, device=dev)
            z1 = z1.expand(sel_emb.shape[0], -1, -1, -1).contiguous()
            z0 = _sample_euler(model, z1, sel_emb, steps=st, cfg=a.cfg, rf_mode=a.rf_mode)
            rows_z.append(z0.cpu())
        # [n_prompts * n_seeds, C, H, W] 按「行=提示词, 列=种子」排布
        grid_z = torch.stack(rows_z, dim=1).reshape(-1, cfg.latent_ch, a.latent_hw, a.latent_hw)
        sampled_latents[st] = grid_z

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    vae = _load_dcae(a.dcae_ckpt, a.efficientvit_dir, dev)
    saved_sheets = []
    with torch.no_grad():
        for st, grid_z in sampled_latents.items():
            imgs: List[Image.Image] = []
            for i in range(0, grid_z.shape[0], 4):
                z_batch = (grid_z[i:i + 4].to(dev) / a.scale)
                dec = vae.decode(z_batch).clamp(-1.0, 1.0)
                arr = ((dec + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
                arr = arr.permute(0, 2, 3, 1).cpu().numpy()
                for im_np in arr:
                    imgs.append(Image.fromarray(im_np))
            sheet = _make_grid(imgs, rows=sel_emb.shape[0], cols=a.n_seeds)
            sheet_p = out_dir / f"sheet_s{st}_cfg{int(a.cfg)}.png"
            sheet.save(sheet_p)
            saved_sheets.append(str(sheet_p))
            if a.save_singles:
                n_p = sel_emb.shape[0]
                for idx_im, im in enumerate(imgs):
                    p_i, s_j = divmod(idx_im, a.n_seeds)
                    sp = out_dir / f"single_p{p_i}_s{s_j}_step{st}.png"
                    im.save(sp)
            print(f"  [已解码] {st:2d} 步 (cfg={a.cfg}) -> {sheet_p}", flush=True)

    meta_p = out_dir / "prompts_meta.json"
    meta_p.write_text(
        json.dumps({"ckpt": str(a.ckpt), "val_range": [start, end], "prompts": sel_txt, "sheets": saved_sheets},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
