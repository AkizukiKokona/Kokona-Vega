"""将本地 curated_danbooru parquet 分片批量预编码为 512×512 DC-AE 32× latent。

严格按顺序读取前 `--limit` 条，与对应 text_emb（如 entags_8000.pt）保持 1-to-1 对齐。

用法：
    python tools/encode_shards_512.py \
        --shard-dir <path/to/_shards> \
        --dcae-ckpt <path/to/dc_ae_f32c32_sana_1.0.safetensors> \
        --efficientvit-dir <path/to/vendor/efficientvit> \
        --limit 8000 --size 512 --batch 8 \
        --out out/s4_next/dan8k_latents_512.pt
"""
from __future__ import annotations

import argparse
import gc
import io
import sys
import time
import types
from pathlib import Path
from typing import List, Optional

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

SCALE_FACTOR = 0.41407


def _load_dcae(dcae_ckpt: str, efficientvit_dir: str, dev: torch.device):
    sys.path.insert(0, str(Path(efficientvit_dir).resolve()))
    try:
        import onnxsim  # noqa: F401
    except ImportError:
        m = types.ModuleType("onnxsim")
        m.simplify = None  # type: ignore[attr-defined]
        sys.modules["onnxsim"] = m
    from efficientvit.models.efficientvit.dc_ae import DCAE, dc_ae_f32c32  # type: ignore
    from safetensors.torch import load_file  # type: ignore

    cfg = dc_ae_f32c32("dc-ae-f32c32-sana-1.0", None)
    vae = DCAE(cfg).eval().to(dev).float()
    sd = load_file(dcae_ckpt)
    miss, unexp = vae.load_state_dict(sd, strict=False)
    if len(miss) > 10 or len(unexp) > 10:
        raise RuntimeError(f"DC-AE 权重未正确加载: missing={len(miss)}, unexp={len(unexp)}")
    return vae


def _prep_image(raw: bytes, size: int) -> Optional[torch.Tensor]:
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:  # noqa: BLE001
        return None
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    im = im.resize((size, size), Image.LANCZOS)
    arr = np.asarray(im, dtype="uint8").copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Parquet 分片 512x512 DC-AE 预编码")
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--dcae-ckpt", required=True)
    ap.add_argument("--efficientvit-dir", required=True)
    ap.add_argument("--limit", type=int, default=8000)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="out/s4_next/dan8k_latents_512.pt")
    a = ap.parse_args(argv)

    out_p = Path(a.out)
    if out_p.exists():
        print(f"已存在缓存：{out_p}，直接跳过编码", flush=True)
        return 0

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = _load_dcae(a.dcae_ckpt, a.efficientvit_dir, dev)
    shards = sorted(Path(a.shard_dir).glob("*.parquet"))
    if not shards:
        print(f"⛔ 未找到 parquet 分片：{a.shard_dir}", flush=True)
        return 1

    grid = a.size // 32
    all_z = torch.zeros((a.limit, 32, grid, grid), dtype=torch.float16)
    bad_indices: List[int] = []

    buf_imgs: List[torch.Tensor] = []
    buf_idx: List[int] = []
    idx = 0
    t0 = time.perf_counter()

    def _flush() -> None:
        if not buf_imgs:
            return
        x = torch.stack(buf_imgs, dim=0).to(dev)
        with torch.no_grad():
            z = (vae.encode(x) * SCALE_FACTOR).to(torch.float16).cpu()
        for k, zi in zip(buf_idx, z):
            all_z[k] = zi
        buf_imgs.clear()
        buf_idx.clear()

    for sp in shards:
        pf = pq.ParquetFile(sp)
        for batch in pf.iter_batches(batch_size=128, columns=["image"]):
            for row in batch.to_pylist():
                if idx >= a.limit:
                    break
                ten = _prep_image(row["image"], a.size)
                if ten is None:
                    bad_indices.append(idx)
                else:
                    buf_imgs.append(ten)
                    buf_idx.append(idx)
                    if len(buf_imgs) >= a.batch:
                        _flush()
                idx += 1
                if idx % 1000 == 0:
                    print(f"  [DC-AE {a.size}²] {idx}/{a.limit} | bad={len(bad_indices)} | {time.perf_counter()-t0:.1f}s", flush=True)
            if idx >= a.limit:
                break
        if idx >= a.limit:
            break

    _flush()
    del vae
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    all_z = all_z[:idx]
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "z": all_z, "scale": SCALE_FACTOR, "size": a.size,
        "count": idx, "bad_indices": bad_indices,
    }, out_p)
    print(f"  [完成] {tuple(all_z.shape)} bad={len(bad_indices)} -> {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
