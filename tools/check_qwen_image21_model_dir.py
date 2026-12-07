#!/usr/bin/env python3
"""Verify Qwen-Image-2.1-AX8860 model directory integrity and Base/LoRA tier coverage (tiercov style)."""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
from pathlib import Path


def parse_int(shape: str, key: str) -> int:
    m = re.search(rf"\b{re.escape(key)}\s+(\d+)\b", shape)
    if not m:
        raise ValueError(f"Missing '{key}' in shape: {shape!r}")
    return int(m.group(1))


def calc_dims(target_area: int, ratio: float) -> tuple[int, int]:
    w = math.sqrt(target_area * ratio)
    h = w / ratio
    return int(round(w / 32.0)) * 32, int(round(h / 32.0)) * 32


def check_dir(root: Path) -> int:
    errors: list[str] = []

    desc_path = root / "axdiffusion.json"
    if not desc_path.exists():
        print("FAIL: missing axdiffusion.json")
        return 1
    desc = json.loads(desc_path.read_text())
    print(f"arch={desc.get('arch')} tasks={desc.get('tasks')} default_steps={desc.get('default_steps')}")

    mf_path = root / "axmodels/manifest.json"
    mf_raw = mf_path.read_text()
    for forbidden in ("/data2/", "/data/", "/home/", "/mnt/"):
        if forbidden in mf_raw:
            errors.append(f"Absolute path fragment '{forbidden}' found in axmodels/manifest.json")

    models = json.loads(mf_raw)["models"]
    purposes = collections.Counter(m["purpose"] for m in models)
    print(f"manifest entries={len(models)}")
    for k, v in sorted(purposes.items()):
        print(f"  {k:24s}: {v}")

    # Verify every manifest file exists, is relative, and matches byte size
    for m in models:
        rel = m["file"]
        if rel.startswith("/") or ".." in Path(rel).parts:
            errors.append(f"Non-local manifest file path: {rel}")
            continue
        fp = root / "axmodels" / rel
        if not fp.exists():
            errors.append(f"Missing axmodel file: {rel}")
        elif fp.stat().st_size != int(m["bytes"]):
            errors.append(f"Byte size mismatch for {rel}: disk={fp.stat().st_size} manifest={m['bytes']}")
        if "padded" not in m["shape"] or "granule" not in m["shape"]:
            errors.append(f"Shape missing padded/granule metadata: {m['purpose']} -> {m['shape']!r}")

    # Verify required non-axmodel assets
    te_w_mf_path = root / "text_encoder/weights/manifest.json"
    te_prefix3_required = True
    if te_w_mf_path.exists():
        te_w_mf = json.loads(te_w_mf_path.read_text())
        te_meta = te_w_mf.get("_meta", {})
        if isinstance(te_meta, dict) and te_meta.get("prefix3_required") is False:
            te_prefix3_required = False
        for k, v in te_w_mf.items():
            if k == "_meta" or not isinstance(v, dict):
                continue
            bp = root / f"text_encoder/weights/{k}.bin"
            if not bp.exists():
                errors.append(f"Missing TE weight bank: text_encoder/weights/{k}.bin")
            elif bp.stat().st_size != int(v["bytes"]):
                errors.append(f"TE weight size mismatch for {k}.bin: disk={bp.stat().st_size} manifest={v['bytes']}")

    required_files = [
        "README.md",
        "tokenizer/tokenizer.json",
        "text_encoder/embed_tokens.safetensors",
        "text_encoder/weights/manifest.json",
        "vit/pos_embed.safetensors",
        "dit/blocks_layout.json",
        "dit/aux_weights.safetensors",
        "vae/config.json",
        "vae/mid_attn_weights.safetensors",
    ]
    if te_prefix3_required:
        required_files.append("text_encoder/prefix3.safetensors")
    for rel in required_files:
        if not (root / rel).exists():
            errors.append(f"Missing required asset: {rel}")
    for b in range(32):
        if not (root / f"dit/blocks/block_{b:02d}.bin").exists():
            errors.append(f"Missing DiT block weight block_{b:02d}.bin")

    # Collect tiers per variant (Base / r64 / r128)
    variants = [
        ("base", "dit-prefill", "dit-target"),
        ("lora-r64", "dit-prefill-lora-r64", "dit-target-lora-r64"),
        ("lora-r128", "dit-prefill-lora-r128", "dit-target-lora-r128"),
    ]
    prefill_tiers: dict[str, list[int]] = {}
    target_tiers: dict[str, list[tuple[int, int]]] = {}
    for vname, p_purp, t_purp in variants:
        pt = sorted(parse_int(m["shape"], "padded") for m in models if m["purpose"] == p_purp)
        tt = sorted(
            (parse_int(m["shape"], "target"), parse_int(m["shape"], "prefix"))
            for m in models
            if m["purpose"] == t_purp
        )
        prefill_tiers[vname] = pt
        target_tiers[vname] = tt

    # Ensure all 3 variants (base, r64, r128) have identical tier grids
    for vname in ("lora-r64", "lora-r128"):
        if prefill_tiers[vname] != prefill_tiers["base"]:
            errors.append(f"Prefill tier mismatch between base and {vname}")
        if target_tiers[vname] != target_tiers["base"]:
            errors.append(f"Target tier mismatch between base and {vname}")

    img_in_tiers = sorted(parse_int(m["shape"], "padded") for m in models if m["purpose"] == "dit-img-in")
    nout_tiers = sorted(parse_int(m["shape"], "padded") for m in models if m["purpose"] == "dit-norm-proj-out")
    vit_tiers = sorted(parse_int(m["shape"], "padded") for m in models if m["purpose"] == "vit-block")
    vae_dec_mid = sorted(parse_int(m["shape"], "padded") for m in models if m["purpose"] == "vae-dec-mid-attn")
    vae_enc_mid = sorted(parse_int(m["shape"], "padded") for m in models if m["purpose"] == "vae-enc-mid-attn")

    if img_in_tiers != nout_tiers:
        errors.append(f"DiT aux tiers mismatch: img_in={img_in_tiers} vs norm_proj_out={nout_tiers}")
    if vae_dec_mid != vae_enc_mid:
        errors.append(f"VAE mid_attn tiers mismatch: dec={vae_dec_mid} vs enc={vae_enc_mid}")

    def pick_1d(tiers: list[int], need: int) -> int | None:
        for t in tiers:
            if t >= need:
                return t
        return None

    def pick_target(tiers: list[tuple[int, int]], need_tgt: int, need_pfx: int) -> tuple[int, int] | None:
        # Smallest s_target >= need_tgt, then smallest s_prefix >= need_pfx
        cands = [pair for pair in tiers if pair[0] >= need_tgt and pair[1] >= need_pfx]
        if not cands:
            return None
        return min(cands, key=lambda p: (p[0], p[1]))

    # --- Tiercov matrix: T2I resolutions (512 .. 2048, multi-aspect) + prompt lengths 1..512 ---
    t2i_sizes = [
        (512, 512), (672, 384), (384, 672),
        (768, 768), (1024, 576), (576, 1024),
        (1024, 1024), (1184, 896), (896, 1184), (1248, 832), (832, 1248),
        (1344, 768), (768, 1344), (1376, 768), (768, 1376),
        (1536, 1536), (1792, 1344), (1344, 1792),
        (2048, 2048), (2400, 1792), (1792, 2400),
    ]
    t2i_checked = 0
    for w, h in t2i_sizes:
        tgt_tok = (w // 16) * (h // 16)
        for text_tok in (16, 43, 128, 256, 512):
            used = text_tok + tgt_tok
            for vname in ("base", "lora-r64", "lora-r128"):
                sp = pick_1d(prefill_tiers[vname], used)
                st = pick_target(target_tiers[vname], tgt_tok, text_tok)
                if sp is None:
                    errors.append(f"T2I gap ({vname}): {w}x{h} text={text_tok} used={used} has no prefill tier")
                if st is None:
                    errors.append(f"T2I gap ({vname}): {w}x{h} text={text_tok} tgt={tgt_tok} has no target tier")
            if pick_1d(img_in_tiers, tgt_tok) is None:
                errors.append(f"T2I gap (aux): {w}x{h} tgt={tgt_tok} has no img_in/norm_proj_out tier")
            if pick_1d(vae_dec_mid, tgt_tok) is None:
                errors.append(f"T2I gap (vae-dec): {w}x{h} tgt={tgt_tok} has no vae-dec-mid-attn tier")
            t2i_checked += 1

    # --- Tiercov matrix: Edit 1..3 refs (including odd 1448x1086 -> 1184x896) across target sizes ---
    edit_cases = [
        # (target_w, target_h, [(raw_w, raw_h), ...], text_tok)
        (1024, 1024, [(1024, 1024)], 256),
        (1024, 1024, [(1448, 1086)], 256),
        (1024, 1024, [(1024, 1024), (1024, 1024)], 256),
        (1024, 1024, [(1448, 1086), (1086, 1448)], 256),
        (1024, 1024, [(1024, 1024), (1024, 1024), (1024, 1024)], 256),
        (768, 1344, [(1024, 1024)], 256),
        (1344, 768, [(1448, 1086)], 256),
        (1184, 896, [(1448, 1086), (1024, 1024)], 256),
        (1536, 1536, [(1024, 1024)], 256),
        (1536, 1536, [(1024, 1024), (1024, 1024)], 256),
        (2048, 2048, [(1024, 1024)], 256),
    ]
    edit_checked = 0
    for tw, th, refs, text_tok in edit_cases:
        tgt_tok = (tw // 16) * (th // 16)
        ref_tok_sum = 0
        for rw, rh in refs:
            cw, ch = calc_dims(1024 * 1024, rw / rh)
            rtok = (cw // 16) * (ch // 16)
            ref_tok_sum += rtok
            if pick_1d(vit_tiers, rtok) is None:
                errors.append(f"Edit gap (vit): ref {rw}x{rh}->{cw}x{ch} patches={rtok} has no vit-block tier")
            if pick_1d(vae_enc_mid, rtok) is None:
                errors.append(f"Edit gap (vae-enc): ref {rw}x{rh}->{cw}x{ch} ntok={rtok} has no vae-enc-mid-attn tier")
        pfx = ref_tok_sum + text_tok
        used = pfx + tgt_tok
        for vname in ("base", "lora-r64", "lora-r128"):
            sp = pick_1d(prefill_tiers[vname], used)
            st = pick_target(target_tiers[vname], tgt_tok, pfx)
            if sp is None:
                errors.append(f"Edit gap ({vname}): {tw}x{th} {len(refs)}refs pfx={pfx} used={used} no prefill tier")
            if st is None:
                errors.append(f"Edit gap ({vname}): {tw}x{th} {len(refs)}refs tgt={tgt_tok} pfx={pfx} no target tier")
        edit_checked += 1

    total_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    print(f"tiercov: T2I cases={t2i_checked} Edit cases={edit_checked} (all x Base/r64/r128)")
    print(f"total model bytes={total_bytes} ({total_bytes / (1024**3):.2f} GiB)")

    if errors:
        print(f"FAIL: {len(errors)} errors:")
        for e in errors[:30]:
            print("  -", e)
        return 1
    print("PASS: model directory integrity & Base/LoRA tier coverage OK (0 gaps)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    return check_dir(ap.parse_args().root)


if __name__ == "__main__":
    raise SystemExit(main())
