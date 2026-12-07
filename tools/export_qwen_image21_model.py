#!/usr/bin/env python3
"""Export self-contained Qwen-Image-2.1-AX8860 model directory for axdiffusion.cpp.

Generates:
  <out>/
    axdiffusion.json
    README.md (empty placeholder)
    axmodels/
      manifest.json          (H3-compatible relative manifest with purpose, shape, padded, granule, signature)
      dit/                   (36 base+LoRA prefill + 72 base+LoRA target + 14 aux = 122 axmodels)
      te/                    (1 headless det prefill + 8 modular ViT = 9 axmodels)
      vae/                   (14 decoder + 13 encoder = 27 axmodels)
    tokenizer/               (tokenizer.json, tokenizer_config.json)
    text_encoder/
      weights/               (36-layer NVFP4 g0_b0_*.bin + manifest.json)
      embed_tokens.safetensors  ([151936, 4096] BF16)
      prefix3.safetensors       ([3, 4096] BF16 constant system+user prefix correction)
    vit/
      weights/               (patch_embed, blk0..26, merger_main, merger_ds0..2)
      pos_embed.safetensors  ([2304, 1152] BF16)
    dit/
      blocks/                (block_00..31.bin NVFP4)
      blocks_layout.json
      aux_weights.safetensors   (9 BF16 aux weights)
    vae/
      config.json
      mid_attn_weights.safetensors
      schedule_spec.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import safe_open, save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    real_src = src.resolve()
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(real_src, dst)
            return
        except OSError:
            pass
    shutil.copy2(real_src, dst)


def convert_sig(sig: dict | None) -> tuple[list[str], list[list[int]], list[str], list[list[int]]]:
    if not sig:
        return [], [], [], []
    in_names, in_shapes = [], []
    for item in sig.get("inputs", []):
        in_names.append(item["name"])
        in_shapes.append([int(x) for x in item["shape"]])
    out_names, out_shapes = [], []
    for item in sig.get("outputs", []):
        out_names.append(item["name"])
        out_shapes.append([int(x) for x in item["shape"]])
    return in_names, in_shapes, out_names, out_shapes


def make_manifest_entry(
    rel_file: str,
    kernel: str,
    purpose: str,
    shape: str,
    file_path: Path,
    sig: dict | None = None,
) -> dict:
    entry: dict = {
        "file": rel_file,
        "kernel": kernel,
        "purpose": purpose,
        "shape": shape,
        "bytes": int(file_path.stat().st_size),
    }
    if sig:
        in_names, in_shapes, out_names, out_shapes = convert_sig(sig)
        if in_names:
            entry["input_names"] = in_names
            entry["inputs"] = [[s, item.get("dtype", "")] for s, item in zip(in_shapes, sig.get("inputs", []))]
        if out_names:
            entry["output_names"] = out_names
            entry["outputs"] = [[s, item.get("dtype", "")] for s, item in zip(out_shapes, sig.get("outputs", []))]
    return entry


def export_dit(out: Path, dit_root: Path, copy_mode: str, manifest_models: list[dict]) -> None:
    t0 = time.time()
    # 1) DiT prefill & target axmodels (108)
    dit_mf = json.loads((dit_root / "output/axmodels/manifest.json").read_text())
    for m in dit_mf["models"]:
        src = dit_root / "output/axmodels" / m["file"]
        alias = m["alias"]  # e.g., prefill_s4352.axmodel, target_s4096_p256_r128.axmodel
        rel = f"dit/{alias}"
        dst = out / "axmodels" / rel
        link_or_copy(src, dst, copy_mode)

        mode = m["mode"]
        rank = int(m["lora_rank"])
        if mode == "prefill":
            s_pre = int(m["s_prefill"])
            purpose = "dit-prefill" if rank == 0 else f"dit-prefill-lora-r{rank}"
            shape = f"padded {s_pre} granule 128" + ("" if rank == 0 else f" lora_rank {rank}")
        elif mode == "target":
            s_tgt = int(m["s_target"])
            s_pfx = int(m["s_prefix"])
            purpose = "dit-target" if rank == 0 else f"dit-target-lora-r{rank}"
            shape = f"target {s_tgt} prefix {s_pfx} padded {s_tgt} granule 128" + (
                "" if rank == 0 else f" lora_rank {rank}"
            )
        else:
            raise ValueError(f"Unexpected DiT mode: {mode}")

        manifest_models.append(
            make_manifest_entry(rel, m["kernel"], purpose, shape, dst, m.get("signature"))
        )

    # 2) DiT aux axmodels (14)
    aux_mf = json.loads((dit_root / "output/axmodels_aux/manifest.json").read_text())
    for m in aux_mf["models"]:
        src = dit_root / "output/axmodels_aux" / m["file"]
        alias = m["alias"]
        rel = f"dit/{alias}"
        dst = out / "axmodels" / rel
        link_or_copy(src, dst, copy_mode)

        mode = m["mode"]
        s_tok = int(m["s_tokens"])
        purpose = "dit-img-in" if mode == "img_in" else "dit-norm-proj-out"
        shape = f"padded {s_tok} granule 128"
        manifest_models.append(
            make_manifest_entry(rel, m["kernel"], purpose, shape, dst, m.get("signature"))
        )

    # 3) DiT 32 NVFP4 block weights + layout
    pkg_dir = dit_root / "output/all32_pkg"
    for b in range(32):
        link_or_copy(pkg_dir / "blocks" / f"block_{b:02d}.bin", out / "dit/blocks" / f"block_{b:02d}.bin", copy_mode)
    link_or_copy(pkg_dir / "blocks_layout.json", out / "dit/blocks_layout.json", "copy")

    # 4) DiT aux weights (convert aux_weights.npz -> aux_weights.safetensors as BF16)
    aux_npz = np.load(pkg_dir / "aux_weights.npz")
    aux_tensors = {}
    for k in aux_npz.files:
        arr = aux_npz[k]
        if arr.dtype == np.uint16:
            aux_tensors[k] = torch.from_numpy(arr.copy()).view(torch.bfloat16)
        else:
            aux_tensors[k] = torch.from_numpy(arr.copy())
    save_file(aux_tensors, str(out / "dit/aux_weights.safetensors"))
    print(f"[export_dit] done in {time.time() - t0:.1f}s (122 axmodels + 32 blocks + aux)", flush=True)


def export_te_and_vit(
    out: Path,
    te_root: Path,
    hf_model_dir: Path,
    ref_dir: Path,
    copy_mode: str,
    manifest_models: list[dict],
    te_quant: str = "fp8_tensor",
) -> None:
    t0 = time.time()
    # 1) Tokenizer
    proc_dir = hf_model_dir / "processor"
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        if (proc_dir / fn).exists():
            link_or_copy(proc_dir / fn, out / "tokenizer" / fn, "copy")

    # 2) TE LLM headless det prefill axmodel
    if te_quant == "fp8_tensor":
        llm_ax_src = te_root / "output/crun_fp8/qwen3vl8b_prefill256_headless_fp8_det.axmodel"
        llm_rel = "te/qwen3vl8b_prefill256_headless_fp8_det.axmodel"
        llm_kernel = "qwen3vl8b_prefill256_headless_fp8_det"
        llm_shape = "256-row headless prefill fp8_tensor padded 256 max_pages 36 granule 256"
        llm_w_src = te_root / "output/board_stage_fp8/llm_weights"
    elif te_quant == "nvfp4":
        llm_ax_src = te_root / "output/crun_det/qwen3vl8b_prefill256_headless_det.axmodel"
        llm_rel = "te/qwen3vl8b_prefill256_headless_det.axmodel"
        llm_kernel = "qwen3vl8b_prefill256_headless_det"
        llm_shape = "256-row headless prefill nvfp4 padded 256 max_pages 36 granule 256"
        llm_w_src = te_root / "output/board_stage/llm_weights"
    else:
        raise ValueError(f"Unsupported te_quant: {te_quant}")

    llm_dst = out / "axmodels" / llm_rel
    link_or_copy(llm_ax_src, llm_dst, copy_mode)
    manifest_models.append(
        make_manifest_entry(
            llm_rel,
            llm_kernel,
            "text-prefill",
            llm_shape,
            llm_dst,
        )
    )

    # 3) TE LLM 36-layer weights
    llm_w_dst = out / "text_encoder/weights"
    if llm_w_dst.exists():
        shutil.rmtree(llm_w_dst)
    llm_w_dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(llm_w_src.iterdir()):
        if p.is_file():
            link_or_copy(p, llm_w_dst / p.name, copy_mode if p.suffix == ".bin" else "copy")

    # 4) embed_tokens.safetensors ([151936, 4096] BF16) + vit/pos_embed.safetensors ([2304, 1152] BF16)
    te_hf_dir = hf_model_dir / "text_encoder"
    wm = json.loads((te_hf_dir / "model.safetensors.index.json").read_text())["weight_map"]

    emb_key = "model.language_model.embed_tokens.weight"
    with safe_open(str(te_hf_dir / wm[emb_key]), framework="pt", device="cpu") as sf:
        emb = sf.get_tensor(emb_key).to(torch.bfloat16).contiguous()
    (out / "text_encoder").mkdir(parents=True, exist_ok=True)
    save_file({"embed_tokens": emb}, str(out / "text_encoder/embed_tokens.safetensors"))

    pos_key = "model.visual.pos_embed.weight"
    with safe_open(str(te_hf_dir / wm[pos_key]), framework="pt", device="cpu") as sf:
        pos_emb = sf.get_tensor(pos_key).to(torch.bfloat16).contiguous()
    (out / "vit").mkdir(parents=True, exist_ok=True)
    save_file({"pos_embed": pos_emb}, str(out / "vit/pos_embed.safetensors"))

    # 5) Optional 24 KiB prefix3 correction table (NVFP4 only; hurts FP8 typography)
    p3_dst = out / "text_encoder/prefix3.safetensors"
    if te_quant == "nvfp4":
        t2i_te = torch.load(ref_dir / "t2i_te.pt", map_location="cpu", weights_only=False)
        prefix3 = t2i_te["prompt_embeds"][0, :3].to(torch.bfloat16).contiguous()
        assert tuple(prefix3.shape) == (3, 4096), prefix3.shape
        save_file({"prefix3": prefix3}, str(p3_dst))
    elif p3_dst.exists():
        p3_dst.unlink()

    # 6) ViT axmodels (8 files)
    vit_ax_dir = te_root / "output/crun_vit_edit1024/axmodels"
    vit_specs = [
        ("qwen3vl8b_vit_patch_embed512_bf16.axmodel", "vit_patch_embed512", "vit-patch-embed", "padded 512 granule 512"),
        ("qwen3vl8b_vit_merger_main512_bf16.axmodel", "vit_merger_main512", "vit-merger-main", "padded 512 granule 512"),
        ("qwen3vl8b_vit_merger_ds512_bf16.axmodel", "vit_merger_ds512", "vit-merger-ds", "padded 512 granule 512"),
    ]
    for n_tier in (1536, 2560, 4608, 9728, 16896):
        vit_specs.append(
            (
                f"qwen3vl8b_vit_block{n_tier}_bf16.axmodel",
                f"vit_block{n_tier}",
                "vit-block",
                f"padded {n_tier} granule 128",
            )
        )
    for fn, kernel, purpose, shape in vit_specs:
        src = vit_ax_dir / fn
        rel = f"te/{fn}"
        dst = out / "axmodels" / rel
        link_or_copy(src, dst, copy_mode)
        manifest_models.append(make_manifest_entry(rel, kernel, purpose, shape, dst))

    # 7) ViT weights
    vit_w_src = te_root / "output/board_stage/vit_weights"
    vit_w_dst = out / "vit/weights"
    vit_w_dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(vit_w_src.iterdir()):
        if p.is_file():
            link_or_copy(p, vit_w_dst / p.name, copy_mode)

    print(f"[export_te_and_vit] done in {time.time() - t0:.1f}s (9 axmodels + LLM/ViT weights + embed_tokens + prefix3)", flush=True)


def export_vae(
    out: Path,
    vae_root: Path,
    hf_model_dir: Path,
    copy_mode: str,
    manifest_models: list[dict],
) -> None:
    t0 = time.time()
    vae_mf = json.loads((vae_root / "build/final/MANIFEST.json").read_text())

    stage_purposes = {
        "dec_s0_pre_lat24.axmodel": ("vae-dec-s0-pre", "lat 24 padded 24 granule 24"),
        "dec_s0_post_lat24.axmodel": ("vae-dec-s0-post", "lat 24 padded 24 granule 24"),
        "dec_s12_lat24.axmodel": ("vae-dec-s12", "lat 24 padded 24 granule 24"),
        "dec_s3_lat24.axmodel": ("vae-dec-s3", "lat 24 padded 24 granule 24"),
        "dec_s4a.axmodel": ("vae-dec-s4a", "lat 16 padded 16 granule 16"),
        "dec_s4b.axmodel": ("vae-dec-s4b", "lat 16 padded 16 granule 16"),
        "dec_s5.axmodel": ("vae-dec-s5", "lat 16 padded 16 granule 16"),
        "enc_s0a.axmodel": ("vae-enc-s0a", "lat 16 padded 16 granule 16"),
        "enc_s0b.axmodel": ("vae-enc-s0b", "lat 16 padded 16 granule 16"),
        "enc_s1_lat24.axmodel": ("vae-enc-s1", "lat 24 padded 24 granule 24"),
        "enc_s2_lat24.axmodel": ("vae-enc-s2", "lat 24 padded 24 granule 24"),
        "enc_s3_pre_lat24.axmodel": ("vae-enc-s3-pre", "lat 24 padded 24 granule 24"),
        "enc_s3_post_lat24.axmodel": ("vae-enc-s3-post", "lat 24 padded 24 granule 24"),
    }

    for group in ("decoder_stages", "encoder_stages"):
        for item in vae_mf[group]:
            fn = item["name"]
            src = vae_root / "build/final" / fn
            rel = f"vae/{fn}"
            dst = out / "axmodels" / rel
            link_or_copy(src, dst, copy_mode)
            purpose, shape = stage_purposes[fn]
            manifest_models.append(make_manifest_entry(rel, fn.replace(".axmodel", ""), purpose, shape, dst))

    for group, purpose in (("decoder_mid_attn", "vae-dec-mid-attn"), ("encoder_mid_attn", "vae-enc-mid-attn")):
        for item in vae_mf[group]:
            fn = item["name"]
            src = vae_root / "build/final" / fn
            rel = f"vae/{fn}"
            dst = out / "axmodels" / rel
            link_or_copy(src, dst, copy_mode)
            bucket = int(fn.split("_s")[1].split(".")[0])
            manifest_models.append(
                make_manifest_entry(rel, fn.replace(".axmodel", ""), purpose, f"padded {bucket} granule 128", dst)
            )

    # VAE config.json + schedule_spec.json
    (out / "vae").mkdir(parents=True, exist_ok=True)
    link_or_copy(hf_model_dir / "vae/config.json", out / "vae/config.json", "copy")
    link_or_copy(vae_root / "eval/phase3/cpp_vae_schedule_spec.json", out / "vae/schedule_spec.json", "copy")

    # VAE mid_attn weights (verified against board_npz)
    sd = {}
    for fp in sorted((hf_model_dir / "vae").glob("*.safetensors")):
        with safe_open(str(fp), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if "mid_block.attentions.0." in k:
                    sd[k] = sf.get_tensor(k)

    mid_w = {
        "enc.norm_gamma": sd["encoder.mid_block.attentions.0.norm.gamma"].reshape(768).float().contiguous(),
        "enc.qkv_weight": sd["encoder.mid_block.attentions.0.to_qkv.weight"].reshape(2304, 768).bfloat16().contiguous(),
        "enc.qkv_bias": sd["encoder.mid_block.attentions.0.to_qkv.bias"].reshape(2304).float().contiguous(),
        "enc.proj_weight": sd["encoder.mid_block.attentions.0.proj.weight"].reshape(768, 768).bfloat16().contiguous(),
        "enc.proj_bias": sd["encoder.mid_block.attentions.0.proj.bias"].reshape(768).float().contiguous(),
        "dec.norm_gamma": sd["decoder.mid_block.attentions.0.norm.gamma"].reshape(1152).float().contiguous(),
        "dec.qkv_weight": sd["decoder.mid_block.attentions.0.to_qkv.weight"].reshape(3456, 1152).bfloat16().contiguous(),
        "dec.qkv_bias": sd["decoder.mid_block.attentions.0.to_qkv.bias"].reshape(3456).float().contiguous(),
        "dec.proj_weight": sd["decoder.mid_block.attentions.0.proj.weight"].reshape(1152, 1152).bfloat16().contiguous(),
        "dec.proj_bias": sd["decoder.mid_block.attentions.0.proj.bias"].reshape(1152).float().contiguous(),
    }

    # Cross-check against board_npz reference weights
    for role, npz_name in (("enc", "enc_mid_attn_s4096_fp32ref.npz"), ("dec", "dec_mid_attn_s4096_fp32ref.npz")):
        ref_npz = np.load(vae_root / "eval/board_npz" / npz_name)
        for field in ("norm_gamma", "qkv_weight", "qkv_bias", "proj_weight", "proj_bias"):
            got = mid_w[f"{role}.{field}"]
            ref = ref_npz[field]
            got_np = got.view(torch.uint16).numpy() if got.dtype == torch.bfloat16 else got.numpy()
            assert got_np.shape == ref.shape and np.array_equal(got_np, ref), f"VAE mid_attn mismatch on {role}.{field}"

    save_file(mid_w, str(out / "vae/mid_attn_weights.safetensors"))
    print(f"[export_vae] done in {time.time() - t0:.1f}s (27 axmodels + config + mid_attn_weights verified)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data2/qsmall/qimg21/cpp/model/Qwen-Image-2.1-AX8860"))
    ap.add_argument("--dit-root", type=Path, default=Path("/data2/qsmall/qimg21/dit"))
    ap.add_argument("--te-root", type=Path, default=Path("/data2/qsmall/qimg21/te"))
    ap.add_argument("--vae-root", type=Path, default=Path("/data2/qsmall/qimg21/vae"))
    ap.add_argument("--hf-model", type=Path, default=Path("/data/junda/models/Qwen-Image-2.1"))
    ap.add_argument("--ref-dir", type=Path, default=Path("/data2/qsmall/qimg21/ref"))
    ap.add_argument("--copy-mode", choices=("copy", "hardlink"), default="copy")
    ap.add_argument("--te-quant", choices=("fp8_tensor", "nvfp4"), default="fp8_tensor")
    args = ap.parse_args()

    t_all = time.time()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "axmodels").mkdir(parents=True, exist_ok=True)

    manifest_models: list[dict] = []
    export_dit(out, args.dit_root, args.copy_mode, manifest_models)
    export_te_and_vit(
        out, args.te_root, args.hf_model, args.ref_dir, args.copy_mode, manifest_models, te_quant=args.te_quant
    )
    export_vae(out, args.vae_root, args.hf_model, args.copy_mode, manifest_models)

    # Ensure zero absolute paths anywhere in manifest
    mf_text = json.dumps({"models": manifest_models}, indent=2)
    assert "/data2/" not in mf_text and "/data/" not in mf_text and "/home/" not in mf_text, "Absolute path leaked into manifest!"
    (out / "axmodels/manifest.json").write_text(mf_text + "\n")

    # axdiffusion.json
    desc = {
        "arch": "qwen_image21",
        "name": "Qwen-Image-2.1-AX8860",
        "tasks": ["txt2img", "edit"],
        "default_steps": 40,
        "lora_8step_default_steps": 8,
        "max_references": 3,
        "vae_scale_factor": 16,
        "size_multiple": 32,
        "text_encoder_quant": args.te_quant,
        "components": {
            "tokenizer": "tokenizer",
            "text_encoder": "text_encoder",
            "vit": "vit",
            "dit": "dit",
            "vae": "vae",
        },
    }
    (out / "axdiffusion.json").write_text(json.dumps(desc, indent=2) + "\n")

    # Empty README.md per specification
    (out / "README.md").write_text("")

    total_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(
        f"[DONE] Exported {out} in {time.time() - t_all:.1f}s | "
        f"manifest entries={len(manifest_models)} | total={total_bytes / (1024**3):.2f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
