"""从 Danbooru 公开 API 按标签抓取图片并预编码为 512×512 DC-AE latent 与 Qwen3.5 文本 embedding。

用法：
    python tools/prep_tag_512.py \
        --tag deyui --limit 300 --size 512 \
        --dcae-ckpt <path/to/dc_ae_f32c32_sana_1.0.safetensors> \
        --efficientvit-dir <path/to/vendor/efficientvit> \
        --teacher-dir <path/to/models/Qwen3.5-4B-Base> \
        --out-dir out/s4_next/deyui_512
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402

SCALE_FACTOR = 0.41407
TEACHER_LAYERS = (8, 16, 24, 28)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _fetch_danbooru(tag: str, limit: int, img_dir: Path, manifest_p: Path) -> List[Dict]:
    """抓取指定 tag 的静态图片与标签（支持断点跳过已下载文件）。"""
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    seen_ids = set()
    page = 1
    headers = {"User-Agent": "KokonaPolaris-Research/1.0"}

    while len(rows) < limit and page <= 20:
        q = urllib.parse.urlencode({"tags": tag, "limit": 100, "page": page})
        url = f"https://danbooru.donmai.us/posts.json?{q}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                posts = json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"  [!] API page={page} 失败: {type(e).__name__}: {str(e)[:100]}", flush=True)
            break
        if not posts:
            break

        for p in posts:
            pid = p.get("id")
            if not pid or pid in seen_ids:
                continue
            ext = f".{str(p.get('file_ext', '')).lower()}"
            file_url = p.get("large_file_url") or p.get("file_url")
            if ext not in VALID_EXTS or not file_url:
                continue

            local_f = img_dir / f"{pid}{ext}"
            if not local_f.exists() or local_f.stat().st_size < 1024:
                try:
                    img_req = urllib.request.Request(file_url, headers=headers)
                    with urllib.request.urlopen(img_req, timeout=20) as ir:
                        local_f.write_bytes(ir.read())
                except Exception:  # noqa: BLE001
                    continue

            # 组装清晰的多维度标签串（含角色/画师/通用标签）
            parts = []
            for key in ("tag_string_artist", "tag_string_character", "tag_string_copyright", "tag_string_general"):
                val = str(p.get(key) or "").strip()
                if val:
                    parts.append(val.replace(" ", ", ").replace("_", " "))
            prompt = ", ".join(parts)[:400]
            seen_ids.add(pid)
            rows.append({"id": pid, "path": str(local_f), "prompt": prompt})
            if len(rows) >= limit:
                break
        print(f"  [抓取] page={page} | 已就绪 {len(rows)}/{limit}", flush=True)
        page += 1
        time.sleep(0.3)

    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    with manifest_p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def _encode_dcae_512(rows: List[Dict], size: int, dcae_ckpt: str,
                     efficientvit_dir: str, out_pt: Path) -> Tuple[List[Dict], torch.Tensor]:
    """用 MIT 原版 efficientvit DC-AE f32c32 预编码为 [N, 32, H/32, W/32]。"""
    if out_pt.exists():
        obj = torch.load(out_pt, weights_only=False)
        z_all = obj["z"] if isinstance(obj, dict) else obj
        print(f"  [DC-AE 跳过] 已存在 {out_pt} {tuple(z_all.shape)}", flush=True)
        return rows[:z_all.shape[0]], z_all
    sys.path.insert(0, str(Path(efficientvit_dir).resolve()))
    try:
        import onnxsim  # noqa: F401
    except ImportError:
        m = types.ModuleType("onnxsim")
        m.simplify = None  # type: ignore[attr-defined]
        sys.modules["onnxsim"] = m
    from efficientvit.models.efficientvit.dc_ae import DCAE, dc_ae_f32c32  # type: ignore
    from safetensors.torch import load_file  # type: ignore

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dc_ae_f32c32("dc-ae-f32c32-sana-1.0", None)
    vae = DCAE(cfg).eval().to(dev).float()
    sd = load_file(dcae_ckpt)
    vae.load_state_dict(sd, strict=False)

    valid_rows: List[Dict] = []
    latents: List[torch.Tensor] = []
    with torch.no_grad():
        for idx, r in enumerate(rows):
            try:
                im = Image.open(r["path"]).convert("RGB")
            except Exception:  # noqa: BLE001
                continue
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
            im = im.resize((size, size), Image.LANCZOS)
            arr = np.asarray(im, dtype="uint8").copy()
            x = torch.from_numpy(arr).to(dev).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
            z = vae.encode(x) * SCALE_FACTOR
            latents.append(z.cpu().squeeze(0))
            valid_rows.append(r)
            if (idx + 1) % 50 == 0:
                print(f"  [DC-AE {size}²] 已编码 {len(latents)}/{len(rows)}", flush=True)

    del vae
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    z_all = torch.stack(latents, dim=0)
    torch.save({"z": z_all, "scale": SCALE_FACTOR, "size": size}, out_pt)
    print(f"  [DC-AE 完成] {tuple(z_all.shape)} -> {out_pt}", flush=True)
    return valid_rows, z_all


def _encode_qwen_text(rows: List[Dict], teacher_dir: str, out_pt: Path, max_len: int = 48) -> None:
    """用本地 Qwen3.5-4B-Base 抽取多层聚合特征 [N, max_len, 2560]。"""
    if out_pt.exists():
        print(f"  [Qwen3.5 跳过] 已存在 {out_pt}", flush=True)
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(teacher_dir, local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = None
    try:
        from transformers import BitsAndBytesConfig  # type: ignore
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            teacher_dir, quantization_config=bnb, device_map="cuda",
            trust_remote_code=True, local_files_only=True,
        ).eval()
    except Exception:  # noqa: BLE001
        model = AutoModelForCausalLM.from_pretrained(
            teacher_dir, torch_dtype=torch.bfloat16, device_map="auto",
            max_memory={0: "6GiB", "cpu": "16GiB"}, low_cpu_mem_usage=True,
            trust_remote_code=True, local_files_only=True,
        ).eval()

    n_lay = model.config.num_hidden_layers
    use = [i for i in TEACHER_LAYERS if i < n_lay]
    texts = [r["prompt"] for r in rows]
    embs: List[torch.Tensor] = []
    masks: List[torch.Tensor] = []
    dev = next(model.parameters()).device

    with torch.no_grad():
        for i in range(0, len(texts), 16):
            batch_txt = texts[i:i + 16]
            enc = tok(
                batch_txt, padding="max_length", truncation=True,
                max_length=max_len, return_tensors="pt",
            ).to(dev)
            out = model(**enc, output_hidden_states=True)
            hs = torch.stack([out.hidden_states[k + 1] for k in use], dim=0).mean(dim=0)
            embs.append(hs.to(torch.float16).cpu())
            masks.append(enc["attention_mask"].bool().cpu())

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emb_all = torch.cat(embs, dim=0)
    mask_all = torch.cat(masks, dim=0)
    torch.save({
        "emb": emb_all, "mask": mask_all, "texts": texts,
        "layers": use, "teacher": teacher_dir,
    }, out_pt)
    print(f"  [Qwen3.5 完成] {tuple(emb_all.shape)} -> {out_pt}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="512x512 画师数据抓取与预编码流水线")
    ap.add_argument("--tag", default="deyui")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--dcae-ckpt", required=True)
    ap.add_argument("--efficientvit-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--out-dir", default="out/s4_next/deyui_512")
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path("out") / "data" / a.tag / "images"
    manifest_p = out_dir / "manifest.jsonl"

    print(f"=== 准备 {a.tag} {a.size}×{a.size} 数据集 (limit={a.limit}) ===", flush=True)
    rows = _fetch_danbooru(a.tag, a.limit, img_dir, manifest_p)
    if len(rows) < 20:
        print(f"⛔ 有效图片仅 {len(rows)} 张，不足以训练", flush=True)
        return 1

    valid_rows, _ = _encode_dcae_512(
        rows, a.size, a.dcae_ckpt, a.efficientvit_dir, out_dir / f"latents_{a.size}.pt",
    )
    _encode_qwen_text(valid_rows, a.teacher_dir, out_dir / "text_emb.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
