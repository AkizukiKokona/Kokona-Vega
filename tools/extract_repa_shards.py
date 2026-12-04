"""从 parquet 分片批量提取冻结 DINOv2 空间特征，供 Kokona-Vega REPA 对齐训练使用。

用法：
    python tools/extract_repa_shards.py \
        --shard-dir <path/to/_shards> \
        --model-id <path/to/dinov2-base> \
        --limit 8000 --grid 16 --batch 32 \
        --out out/s4_next/dan8k_repa_dino.pt
"""
from __future__ import annotations

import argparse
import io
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
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def _prep_224(raw: bytes) -> Optional[torch.Tensor]:
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:  # noqa: BLE001
        return None
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    im = im.resize((224, 224), Image.BICUBIC)
    arr = np.asarray(im, dtype="uint8").copy()
    return torch.from_numpy(arr).permute(2, 0, 1)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Parquet 分片提取 DINOv2 REPA 空间特征")
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--model-id", default="facebook/dinov2-base")
    ap.add_argument("--limit", type=int, default=8000)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="out/s4_next/dan8k_repa_dino.pt")
    a = ap.parse_args(argv)

    out_p = Path(a.out)
    if out_p.exists():
        print(f"已存在 REPA 缓存：{out_p}，跳过提取", flush=True)
        return 0

    from transformers import AutoImageProcessor, AutoModel  # type: ignore

    shards = sorted(Path(a.shard_dir).glob("*.parquet"))
    if not shards:
        print(f"⛔ 未找到 parquet 分片：{a.shard_dir}", flush=True)
        return 1

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(a.model_id)
    model = AutoModel.from_pretrained(a.model_id, torch_dtype=torch.float16).to(dev).eval()
    mean = torch.tensor(proc.image_mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=dev).view(1, 3, 1, 1)

    all_feats = torch.zeros((a.limit, a.grid * a.grid, 768), dtype=torch.float16)
    buf_imgs: List[torch.Tensor] = []
    buf_idx: List[int] = []
    idx = 0
    t0 = time.perf_counter()

    def _flush() -> None:
        if not buf_imgs:
            return
        x = (torch.stack(buf_imgs).to(dev).float() / 255.0 - mean) / std
        with torch.no_grad():
            out = model(pixel_values=x.to(torch.float16))
            patch = out.last_hidden_state[:, 1:, :].float()
            side = int(round(patch.shape[1] ** 0.5))
            patch_2d = patch.transpose(1, 2).reshape(patch.shape[0], patch.shape[2], side, side)
            if side != a.grid:
                patch_2d = F.interpolate(patch_2d, size=(a.grid, a.grid), mode="bilinear", align_corners=False)
            res = patch_2d.flatten(2).transpose(1, 2).to(torch.float16).cpu()
        for k, fi in zip(buf_idx, res):
            all_feats[k] = fi
        buf_imgs.clear()
        buf_idx.clear()

    for sp in shards:
        pf = pq.ParquetFile(sp)
        for batch in pf.iter_batches(batch_size=128, columns=["image"]):
            for row in batch.to_pylist():
                if idx >= a.limit:
                    break
                ten = _prep_224(row["image"])
                if ten is not None:
                    buf_imgs.append(ten)
                    buf_idx.append(idx)
                    if len(buf_imgs) >= a.batch:
                        _flush()
                idx += 1
                if idx % 2000 == 0:
                    print(f"  [REPA 分片] {idx}/{a.limit} | {time.perf_counter()-t0:.1f}s", flush=True)
            if idx >= a.limit:
                break
        if idx >= a.limit:
            break

    _flush()
    all_feats = all_feats[:idx]
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"feats": all_feats, "model": a.model_id, "grid": a.grid}, out_p)
    print(f"  [REPA 完成] {tuple(all_feats.shape)} -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
