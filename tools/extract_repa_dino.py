"""离线提取冻结视觉编码器（DINOv2）空间特征，供 S4-Next REPA 对齐训练使用。

用法：
    python tools/extract_repa_dino.py \
        --manifest out/s4_next/deyui_512/manifest.jsonl \
        --grid 16 --batch 16 \
        --out out/s4_next/deyui_512/repa_dino.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="提取 DINOv2 REPA 空间特征")
    ap.add_argument("--manifest", required=True, help="含 path 字段的 manifest.jsonl")
    ap.add_argument("--model-id", default="facebook/dinov2-base")
    ap.add_argument("--grid", type=int, default=16, help="目标 latent 空间网格边长（512²=16）")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    out_p = Path(a.out)
    if out_p.exists():
        print(f"已存在 REPA 缓存：{out_p}，跳过提取", flush=True)
        return 0

    from transformers import AutoImageProcessor, AutoModel  # type: ignore

    rows = [json.loads(ln) for ln in Path(a.manifest).read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 提取 REPA 特征 | N={len(rows)} | {a.model_id} | grid={a.grid}×{a.grid} ===", flush=True)

    proc = AutoImageProcessor.from_pretrained(a.model_id)
    model = AutoModel.from_pretrained(a.model_id, torch_dtype=torch.float16).to(dev).eval()

    mean = torch.tensor(proc.image_mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=dev).view(1, 3, 1, 1)

    feats: List[torch.Tensor] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            imgs = []
            for r in chunk:
                im = Image.open(r["path"]).convert("RGB")
                w, h = im.size
                s = min(w, h)
                im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
                im = im.resize((224, 224), Image.BICUBIC)
                arr = np.asarray(im, dtype="uint8").copy()
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            x = (torch.stack(imgs).to(dev).float() / 255.0 - mean) / std
            out = model(pixel_values=x.to(torch.float16))
            # 去掉 CLS token -> [B, 256, 768] -> 插值到 [B, grid*grid, 768]
            patch = out.last_hidden_state[:, 1:, :].float()
            side = int(round(patch.shape[1] ** 0.5))
            patch_2d = patch.transpose(1, 2).reshape(patch.shape[0], patch.shape[2], side, side)
            if side != a.grid:
                patch_2d = F.interpolate(patch_2d, size=(a.grid, a.grid), mode="bilinear", align_corners=False)
            feats.append(patch_2d.flatten(2).transpose(1, 2).to(torch.float16).cpu())

    all_feats = torch.cat(feats, dim=0)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"feats": all_feats, "model": a.model_id, "grid": a.grid}, out_p)
    print(f"  [REPA 完成] {tuple(all_feats.shape)} -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
