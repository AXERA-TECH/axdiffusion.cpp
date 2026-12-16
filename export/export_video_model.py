#!/usr/bin/env python3
"""Assemble a MiniMax-H3 video axdiffusion model directory.

The inputs are produced by the video-kernel/weight build task.  This script
only changes containers and layout: DiT `.pt` tensors become safetensors,
audio-VAE weights are baked into the exact kernel input form, AXModels are
copied with stable names, and the manifest carries each compiled signature.
No board runtime is needed to run the export.

Ref2VA (``--video-root`` contains ``weights_ref2va/``) is exported without
duplicating the kernels or VAE weights shared with FL2VA::

    python export/export_video_model.py \
      --video-root /path/to/h3vr2v \
      --weights-dir /path/to/h3vr2v/weights_ref2va \
      --out models/MiniMax-H3-Ref2V-AX8860 \
      --reuse-kernel-model models/MiniMax-H3-AX8860 \
      --kernel-link ../../MiniMax-H3-AX8860/axmodels \
      --vae-link ../MiniMax-H3-AX8860/vae \
      --image-link ../MiniMax-H3-Image-AX8860 \
      --tasks ref2video --reference-short-edge 768

FL2VA copies the official 256 px VAE encoder tile into its own bundle::

    python export/export_video_model.py \
      --video-root /path/to/h3vid \
      --audio-weights /path/to/audio_vae.safetensors \
      --out models/MiniMax-H3-AX8860 \
      --vae-encode-tile /path/to/encode_tile256.axmodel \
      --extra-dit-tiers /path/to/tier_a --extra-dit-tiers /path/to/tier_b

The three model directories should be siblings on the board.  A Ref2VA
export references the FL2VA encoder tile rather than copying it, and fails
early when the sibling FL2VA bundle does not contain it.
Add ``--self-contained`` to copy everything a bundle references in its sibling
directories (text encoder, ViT, shared kernels, VAE weights) into the bundle.
The result has the image model's directory layout and runs on its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


PURPOSES = {
    "minimax_h3_sol_attn_proj_mxfp8": "sol-attn-proj",
    "minimax_h3_sol_block_ffn_mxfp8": "sol-ffn",
    "minimax_h3_sol_embed": "sol-embed",
    "minimax_h3_sol_embed_globals": "sol-embed-globals",
    "minimax_h3_sol_final": "sol-final",
    "minimax_h3_sol_global_attn": "sol-global",
    "minimax_h3_sol_post_attn_mxfp8": "sol-post",
    "minimax_h3_sol_window_attn": "sol-window",
    "minimax_h3_audio_prenet": "audio-prenet",
    "minimax_h3_audio_upsample_stage": "audio-upsample",
    "minimax_h3_audio_postnet": "audio-postnet",
}

UPSAMPLE_RATES = (5, 5, 2, 2, 2, 2, 2)
UPSAMPLE_KERNELS = (9, 9, 4, 4, 4, 4, 4)
RESBLOCK_KERNELS = (3, 7, 11)
RESBLOCK_DILATIONS = (1, 3, 5)
DEC_PROJ_DIM = 2048
DECODER_DIM = 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_axmodel(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)
    return dst.stat().st_size


def copy_kernel_uint8_scales(src: Path, dst: Path) -> int:
    """Copy an AXModel, declaring its E8M0 scale inputs as uint8.

    MXFP8 kernels take their per-32-channel scales as FLOAT8E8M0 graph inputs
    (ONNX element type 24).  Older board runtimes refuse to load that element
    type, although the kernel only reads the bytes.  The inputs are re-declared
    as uint8 (type 2): same byte layout, same host upload, loadable everywhere.
    """
    import onnx

    model = onnx.load(str(src), load_external_data=False)
    changed = 0

    def walk(graph) -> None:
        nonlocal changed
        for group in (graph.input, graph.output, graph.value_info):
            for v in group:
                if v.type.tensor_type.elem_type == 24:
                    v.type.tensor_type.elem_type = 2
                    changed += 1
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    walk(attr.g)

    walk(model.graph)
    if not changed:
        return copy_axmodel(src, dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(model.SerializeToString())
    return dst.stat().st_size


def uint8_scale_signature(signature: dict) -> dict:
    sig = json.loads(json.dumps(signature))
    for item in sig.get("inputs", []):
        if item[1] == "torch.float8_e8m0fnu":
            item[1] = "torch.uint8"
    return sig


def rel(p: Path, root: Path) -> str:
    return str(p.relative_to(root)).replace(os.sep, "/")


def model_source(m: dict, manifest_path: Path, video_root: Path) -> Path:
    """Resolve an axmodel path from a per-family manifest.

    Some manifests store paths relative to the delivery root and some relative
    to their own directory.  Accept both without guessing a filename.
    """
    raw = Path(m["path"])
    candidates = [raw] if raw.is_absolute() else []
    candidates += [
        manifest_path.parent / raw,
        manifest_path.parent / raw.name,
        video_root / "axmodels_video" / raw,
        video_root / "axmodels_video" / raw.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{m.get('kernel', 'axmodel')}: tried {candidates}")


def detect_weights_dir(video_root: Path) -> Path:
    """Return the DiT weight bank for a video root.

    ``weights_video`` is the FL2VA/txt2video export.  Ref2VA ships the same
    layout under ``weights_ref2va``.  Refuse to guess when both are present.
    """
    found = [video_root / name for name in ("weights_video", "weights_ref2va") if (video_root / name).is_dir()]
    if len(found) != 1:
        names = ", ".join(p.name for p in found) or "none"
        raise SystemExit(f"{video_root} must contain exactly one of weights_video/ or weights_ref2va/ (found {names})")
    return found[0]


def export_dit(weights: Path, out: Path) -> list[dict]:
    print("[export] DiT shared weights", flush=True)
    (out / "dit").mkdir(parents=True, exist_ok=True)
    shared_path = out / "dit/shared.safetensors"
    if not shared_path.exists():
        shared = torch.load(weights / "shared.pt", map_location="cpu", weights_only=True, mmap=True)
        save_file(shared, shared_path)
        del shared
    shared = torch.load(weights / "shared.pt", map_location="cpu", weights_only=True, mmap=True)
    print("[export] shared:", len(shared), "tensors", flush=True)
    entries = []
    block_dir = out / "dit/blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    for i in range(50):
        src = weights / "blocks" / f"block{i}.pt"
        if not src.exists():
            raise FileNotFoundError(src)
        dst = block_dir / f"block{i:02d}.safetensors"
        if not dst.exists():
            b = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
            save_file(b, dst)
            del b
        if i == 0 or (i + 1) % 10 == 0:
            print(f"[export] block {i + 1}/50", flush=True)
    return entries


def export_sol(weights: Path, out: Path) -> None:
    print("[export] Sol VAE weights (direct safetensors copy)", flush=True)
    (out / "vae").mkdir(parents=True, exist_ok=True)
    dst = out / "vae/sol_vae_mxfp8.safetensors"
    copy_axmodel(weights, dst)


def bake_audio(weights: Path, out: Path) -> None:
    print("[export] audio VAE weights (kernel-ready bake)", flush=True)
    raw = load_file(str(weights))

    def tensor(name):
        return raw[name]

    def weight(name):
        # The Comfy fp32 bundle stores the already folded weight.  Also accept
        # PyTorch's weight-norm parametrization so other checkpoints work.
        g = f"{name}.parametrizations.weight.original0"
        v = f"{name}.parametrizations.weight.original1"
        if g in raw and v in raw:
            gg, vv = raw[g], raw[v]
            return gg * vv / vv.norm(dim=(1, 2), keepdim=True)
        return raw[f"{name}.weight"]

    def bf(x):
        return x.to(torch.bfloat16).contiguous()

    baked = {
        "in_proj_weight": bf(tensor("dec_in_proj.weight").reshape(DEC_PROJ_DIM, -1)),
        "in_proj_bias": bf(tensor("dec_in_proj.bias")),
        "conv_pre_weight": bf(weight("decoder.conv_pre").permute(2, 0, 1).unsqueeze(0)),
        "conv_pre_scale": torch.ones(1, dtype=torch.bfloat16),
        "conv_pre_scale2": torch.ones(1, dtype=torch.float32),
        "conv_pre_bias": bf(tensor("decoder.conv_pre.bias").reshape(1, -1)),
        "post_snake_alpha": torch.exp(tensor("decoder.activation_post.act.alpha").float()).reshape(1, -1),
        "post_snake_beta": torch.exp(tensor("decoder.activation_post.act.beta").float()).reshape(1, -1),
        "conv_post_weight": bf(weight("decoder.conv_post").permute(2, 0, 1).unsqueeze(0)),
    }
    for index, (stride, kernel) in enumerate(zip(UPSAMPLE_RATES, UPSAMPLE_KERNELS)):
        pre = f"stages.{index}."
        baked[pre + "convt_weight"] = bf(weight(f"decoder.ups.{index}.0").permute(2, 1, 0))
        baked[pre + "convt_scale"] = torch.ones(1, dtype=torch.bfloat16)
        baked[pre + "convt_scale2"] = torch.ones(1, dtype=torch.float32)
        baked[pre + "convt_bias"] = bf(tensor(f"decoder.ups.{index}.0.bias"))
        for block in range(3):
            bp = f"decoder.resblocks.{index * 3 + block}"
            sp = pre + f"b{block}_"
            c1 = [weight(f"{bp}.convs1.{d}").permute(2, 0, 1) for d in range(3)]
            c2 = [weight(f"{bp}.convs2.{d}").permute(2, 0, 1) for d in range(3)]
            for side, values in (("c1", c1), ("c2", c2)):
                baked[sp + side + "_weight"] = bf(torch.stack(values))
                baked[sp + side + "_scale"] = torch.ones(1, dtype=torch.bfloat16)
                baked[sp + side + "_scale2"] = torch.ones(1, dtype=torch.float32)
                baked[sp + side + "_bias"] = bf(
                    torch.stack([tensor(f"{bp}.convs{side[-1]}.{d}.bias") for d in range(3)])
                )
            baked[sp + "snake_alpha"] = torch.exp(
                torch.stack([tensor(f"{bp}.activations.{a}.act.alpha") for a in range(6)]).float()
            ).contiguous()
            baked[sp + "snake_beta"] = torch.exp(
                torch.stack([tensor(f"{bp}.activations.{a}.act.beta") for a in range(6)]).float()
            ).contiguous()
    save_file(baked, out / "vae/audio_vae_baked.safetensors")
    print("[export] audio baked:", len(baked), "tensors", flush=True)


def export_kernels(video_root: Path, out: Path, include_sol: bool) -> list[dict]:
    entries: list[dict] = []
    am = out / "axmodels"
    am.mkdir(parents=True, exist_ok=True)

    dit_specs = []
    for kind in ("base", "lora", "final"):
        for p in sorted((video_root / "axmodels_video").glob(f"{kind}_*/manifest.json")):
            label = p.parent.name
            # This compile was superseded by base_11776_g2048.  Keeping both
            # would make the 11776 padded tier ambiguous.
            if label == "base_11776_g1024":
                continue
            md = json.loads(p.read_text())
            granule = int(md["runtime_granule"])
            tier = "near" if granule == 256 else "high" if granule >= 2048 else "low"
            dit_specs.append((kind, tier, label, p))
    for kind, tier, label, manifest_path in dit_specs:
        md = json.loads(manifest_path.read_text())
        for m in md["models"]:
            src = model_source(m, manifest_path, video_root)
            dst = am / "dit" / f"{kind}_{label}.axmodel"
            size = copy_axmodel(src, dst)
            purpose = {"base": "dit-block", "lora": "dit-block-lora", "final": "dit-final"}[kind]
            if kind == "final":
                shape = f"static sequence, padded {md['padded']}, tier {tier}"
            else:
                shape = (f"runtime sequence, padded {md['padded']}, granule {md['runtime_granule']}, "
                         f"tier {tier}")
            entries.append({"purpose": purpose, "shape": shape, "file": rel(dst, out / "axmodels"),
                            "bytes": size,
                            "signature": m["signature"]})

    sol_dirs = sorted((video_root / "axmodels_video").glob("sol_*x*x*"))
    for sol in sol_dirs:
        mp = sol / "manifest.json"
        if not mp.exists():
            print(f"[export] skip incomplete {sol.name}", flush=True)
            continue
        md = json.loads(mp.read_text())
        for m in md["models"]:
            src = model_source(m, mp, video_root)
            purpose = PURPOSES[m["kernel"]]
            key = hashlib.sha256(json.dumps(m["signature"], sort_keys=True).encode()).hexdigest()[:16]
            dst = am / "sol" / sol.name / f"{purpose}.{key}.axmodel"
            size = copy_kernel_uint8_scales(src, dst)
            entries.append({"purpose": purpose, "shape": f"geometry {sol.name}",
                            "file": rel(dst, out / "axmodels"), "bytes": size,
                            "signature": uint8_scale_signature(m["signature"])})
    if include_sol and not sol_dirs:
        raise SystemExit("no Sol VAE kernels found; pass --without-sol to export the rest")

    audio = video_root / "axmodels_video/audio_vae/manifest.json"
    if not audio.exists():
        raise FileNotFoundError(audio)
    md = json.loads(audio.read_text())
    for m in md["models"]:
        src = model_source(m, audio, video_root)
        purpose = PURPOSES[m["kernel"]]
        key = hashlib.sha256(json.dumps(m["signature"], sort_keys=True).encode()).hexdigest()[:16]
        dst = am / "audio" / f"{purpose}.{key}.axmodel"
        size = copy_axmodel(src, dst)
        entries.append({"purpose": purpose, "shape": "audio 32 kHz BigVGAN",
                        "file": rel(dst, out / "axmodels"), "bytes": size,
                        "signature": m["signature"]})
    return entries


def add_vae_encode_tile(source: Path, out: Path, entries: list[dict]) -> None:
    """Copy the official 256 px image VAE encoder tile."""
    if not source.is_file():
        raise FileNotFoundError(source)
    dst = out / "axmodels/vae/encode_tile256.axmodel"
    size = copy_axmodel(source, dst)
    entries[:] = [e for e in entries if e.get("purpose") != "image-vae-encode"]
    entries.append({"purpose": "image-vae-encode", "shape": "256px tile: encoder + quant_conv",
                    "file": rel(dst, out / "axmodels"), "bytes": size})
    print(f"[export] VAE encoder tile: {size} bytes", flush=True)


def extra_dit_tier_dirs(paths: list[Path]) -> list[Path]:
    """Expand tier directories and parents that contain tier directories."""
    tiers: list[Path] = []
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(path)
        if (path / "manifest.json").is_file():
            tiers.append(path)
            continue
        children = sorted(p for p in path.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
        if not children:
            raise SystemExit(f"--extra-dit-tiers found no tier manifests under {path}")
        tiers.extend(children)
    return tiers


def add_extra_dit_tiers(paths: list[Path], out: Path, entries: list[dict],
                        external_axmodels: Path | None = None,
                        external_prefix: str | None = None) -> None:
    """Merge extra DiT compiles using the same naming and manifest rules as addtier.py.

    Without ``external_axmodels`` the kernels are copied into this bundle.  With
    it, the destination under the sibling FL2VA bundle is checked and recorded
    through ``external_prefix`` instead.
    """
    if not paths:
        return
    tiers = extra_dit_tier_dirs(paths)
    purpose_by_kind = {"base": "dit-block", "lora": "dit-block-lora", "final": "dit-final"}
    for tier_dir in tiers:
        label = tier_dir.name
        kind = label.split("_")[0]
        if kind not in purpose_by_kind:
            raise SystemExit(f"cannot infer DiT tier kind from {label}")
        md = json.loads((tier_dir / "manifest.json").read_text())
        models = md.get("models", [])
        if len(models) != 1 or "signature" not in models[0]:
            raise SystemExit(f"{tier_dir}/manifest.json must describe exactly one signed model")
        srcs = sorted(tier_dir.glob("*.axmodel"))
        if len(srcs) != 1:
            raise SystemExit(f"{tier_dir} must contain exactly one .axmodel, found {len(srcs)}")
        filename = f"{kind}_{label}.axmodel"
        granule = int(md["runtime_granule"])
        tier = "near" if granule == 256 else "high" if granule >= 2048 else "low"
        purpose = purpose_by_kind[kind]
        if kind == "final":
            shape = f"static sequence, padded {md['padded']}, tier {tier}"
        else:
            shape = f"runtime sequence, padded {md['padded']}, granule {granule}, tier {tier}"
        if external_axmodels is None:
            dst = out / "axmodels/dit" / filename
            size = copy_axmodel(srcs[0], dst)
            file = rel(dst, out / "axmodels")
        else:
            dst = external_axmodels / "dit" / filename
            if not dst.is_file():
                raise FileNotFoundError(dst)
            size = dst.stat().st_size
            file = os.path.normpath(f"{external_prefix}/{rel(dst, external_axmodels)}").replace(os.sep, "/")
        entries[:] = [e for e in entries if e.get("file") != file]
        entries.append({"purpose": purpose, "shape": shape, "file": file, "bytes": size,
                        "signature": models[0]["signature"]})
        print(f"[export] extra {purpose}: {file}", flush=True)


def add_masked_vit_attention(source: Path, out: Path, entries: list[dict]) -> None:
    """Copy the key-masked ViT attention kernels (attn_masked_capNNNNN.axmodel).

    Video keyframe grids (30x54, 48x84) are not multiples of 128 patches, which
    the image model's attention kernel requires; the masked variant accepts any
    even grid.  The other ViT kernels come from the image model unchanged.
    """
    found = sorted(source.glob("attn_masked_cap*.axmodel"))
    if not found:
        raise SystemExit(f"no attn_masked_cap*.axmodel in {source}")
    for src in found:
        cap = int(src.stem.rsplit("cap", 1)[1])
        dst = out / "axmodels" / "vit" / src.name
        size = copy_axmodel(src, dst)
        entries.append({"purpose": "vision-vit-attn-masked", "shape": f"runtime grid, cap {cap}, key mask",
                        "file": rel(dst, out / "axmodels"), "bytes": size})
    print(f"[export] masked ViT attention kernels: {len(found)}", flush=True)


def add_image_kernels(manifest: Path, out: Path, image_link: str, entries: list[dict]) -> None:
    """Merge text, ViT and token-refiner entries from an image model.

    The image model's large weight and AXModel directories are not copied.
    Each merged ``file`` is rewritten to a relative path from this bundle's
    ``axmodels/`` directory to the adjacent image-model bundle, so the export
    works on filesystems without symlinks (exFAT).
    """
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    md = json.loads(manifest.read_text())
    selected = [
        dict(m)
        for m in md.get("models", [])
        if m.get("purpose", "").startswith(("text-", "vision-"))
        or m.get("purpose") in ("dit-refiner", "dit-refiner-norm")
    ]
    # The video DiT has the image model's two-layer token refiner.  Each refiner kernel accepts
    # (rows - 512, rows] text rows, so every row tier of the image model is referenced.
    if not any(m["purpose"] == "dit-refiner" for m in selected):
        raise SystemExit(f"no text/vision/refiner entries in {manifest}")
    image_axmodels = out / image_link / "axmodels"
    rel_root = Path(os.path.relpath(image_axmodels, out / "axmodels")).as_posix()
    for m in selected:
        if not os.path.isabs(m["file"]):
            m["file"] = f"{rel_root}/{m['file']}"
    entries.extend(selected)
    # Drop any symlinks left by an earlier export; paths are now self-contained.
    for link in (out / "text_encoder", out / "vit", out / "axmodels/text_encoder"):
        if link.is_symlink():
            link.unlink()
    print(f"[export] external text/ViT/refiner entries: {len(selected)} (path prefix {rel_root})", flush=True)


def reuse_kernel_model(source: Path, out: Path, link: str | None, entries: list[dict]) -> Path:
    """Reuse a complete sibling model's AXModels without copying them.

    Ref2VA uses exactly the FL2VA DiT/Sol/audio/ViT/text kernels.  Only the DiT
    safetensors differ, so recording relative paths keeps the bundle small and
    makes the board layout explicit.
    """
    manifest = source / "axmodels/manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    tile = source / "axmodels/vae/encode_tile256.axmodel"
    if not tile.is_file():
        raise FileNotFoundError(f"FL2VA bundle has no VAE encoder tile: {tile}")
    rel_root = link or Path(os.path.relpath(source / "axmodels", out / "axmodels")).as_posix()
    md = json.loads(manifest.read_text())
    if not any(m.get("purpose") == "image-vae-encode" for m in md.get("models", [])):
        raise SystemExit(f"FL2VA manifest has no image-vae-encode entry: {manifest}")
    kept = 0
    for raw in md.get("models", []):
        m = dict(raw)
        if not os.path.isabs(m["file"]):
            m["file"] = os.path.normpath(f"{rel_root}/{m['file']}").replace(os.sep, "/")
        entries.append(m)
        kept += 1
    print(f"[export] reuse kernel model: {kept} entries (path prefix {rel_root})", flush=True)
    return source / "vae"


def write_config(out: Path, entries: list[dict], image_link: str, vae_link: str, include_sol: bool,
                 tasks: list[str], reference_short_edge: int | None) -> None:
    cfg = out / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    desc = {
        "arch": "minimax-h3-video", "version": 1,
        "components": {"text_encoder": f"{image_link}/text_encoder", "vit": f"{image_link}/vit",
                       "dit": "dit/", "vae": f"{vae_link}/" if vae_link else "vae/"},
        "tasks": tasks,
    }
    if reference_short_edge is not None:
        desc["reference_short_edge"] = reference_short_edge
    (out / "axdiffusion.json").write_text(json.dumps(desc, indent=1) + "\n")
    (out / "axmodels/manifest.json").write_text(json.dumps({"models": entries}, indent=1) + "\n")
    # A stale empty sol_<geometry>/ directory from an earlier export must not make a
    # preset look runnable.  Derive availability from the manifest entries we just
    # wrote and drop any geometry directories that no longer have kernels.
    sol_geoms = {
        e["shape"].split(" ", 1)[1]
        for e in entries
        if e.get("purpose", "").startswith("sol-") and e.get("shape", "").startswith("geometry ")
    }
    sol_root = out / "axmodels/sol"
    if sol_root.is_dir():
        for d in sorted(sol_root.iterdir()):
            if d.is_dir() and d.name not in sol_geoms:
                print(f"[export] prune stale Sol geometry {d.name}", flush=True)
                shutil.rmtree(d, ignore_errors=True)

    def sol_ready(geometry: str) -> bool:
        return include_sol and geometry in sol_geoms

    # Canvases follow upstream adapt_shape_v1 (768 short edge, 768x1344 area cap, nearest 32 px per axis) for the
    # upstream aspect-ratio list; the 480/360/240 classes are ours and 16:9 only.  A preset is usable once its Sol geometry
    # (latent T x H/16 x W/16) is in the model directory.
    def canvas(short_edge: int, aw: int, ah: int) -> tuple[int, int]:
        cap_w = {768: 1344, 480: 864, 360: 640, 240: 427}[short_edge]
        r = aw / ah
        w, h = (short_edge * r, short_edge) if r >= 1 else (short_edge, short_edge / r)
        if w * h > short_edge * cap_w:
            s = (short_edge * cap_w / (w * h)) ** 0.5
            w, h = w * s, h * s
        return max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)

    timing = {3: (73, 22, 122), 5: (124, 37, 207)}
    plist = []
    for short_edge, ratios in ((240, ["16:9"]), (360, ["16:9"]), (480, ["16:9"]), (768, ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"])):
        for ratio in ratios:
            w, h = canvas(short_edge, *map(int, ratio.split(":")))
            for dur, (frames, lt, at) in timing.items():
                geom = f"sol_{lt}x{h // 16}x{w // 16}"
                plist.append({"name": f"{short_edge}p/{ratio}/{dur}s", "width": w, "height": h,
                              "aspect_ratio": ratio, "duration_seconds": dur, "frame_count": frames,
                              "latent": [lt, h // 16, w // 16], "audio_t": at, "sol_ready": sol_ready(geom)})
    # Two-stage 15 s: stage 1 on a half-size canvas, then the LTX refiner and VAE make the 1344x768 video.  Listed only
    # when the refiner files are in the model directory.
    if (out / "refine/ltx_dit/shared.safetensors").exists():
        plist.append({"name": "768p/16:9/15s", "width": 672, "height": 384, "aspect_ratio": "16:9",
                      "duration_seconds": 15, "frame_count": 362, "latent": [107, 24, 42], "audio_t": 603,
                      "sol_ready": False, "refined": True, "output": [1344, 768]})
    presets = {"presets": plist}
    (cfg / "presets.json").write_text(json.dumps(presets, indent=1) + "\n")
    (cfg / "sigma.json").write_text(json.dumps({
        "formula": "sigma_i = shift*q_i/(1+(shift-1)*q_i), q_i=(N-i)/N, then append 0",
        "video_shift": 12.0, "audio_shift": 3.0, "steps": [4, 8], "cfg": False,
        "update": "velocity Euler: denoised=x+sigma*v; ratio=sigma_next/sigma; x=ratio*x+(1-ratio)*denoised"
    }, indent=1) + "\n")
    (cfg / "format.md").write_text(f"""# MiniMax-H3 video model directory

## Components

- `dit/` contains the NVFP4 DiT: `shared.safetensors`, 50 files under
  `dit/blocks/`, and all `*.lora_A` / `*.lora_B` tensors from the turbo LoRA.
  Containers are safetensors; `.payload` is packed E2M1, `.scale` is E4M3,
  `.scale2` is FP32.  The runtime maps these tensors directly.
- `vae/sol_vae_mxfp8.safetensors` is the Sol decoder.  GEMM `weight` is E4M3
  and `weight_scale` is E8M0 bytes (decoded as 2**(code-127), never exp2'ed
  twice).  Block `norm1`, `norm2`, `scale1`, `scale2` are FP32 at kernel bind
  time.
- `vae/audio_vae_baked.safetensors` is already in BigVGAN kernel input form:
  weight-norm folded, SnakeBeta log-scales exponentiated, tap-major layouts,
  dummy scalar scales for the BF16 kernels.
- `text_encoder/` and `vit/` are not copied.  `axdiffusion.json` points the
  `text_encoder` and `vit` components at the adjacent image model:

      "text_encoder": "{image_link}/text_encoder"
      "vit": "{image_link}/vit"

  No symlinks are used, so the directory also works on exFAT.  The manifest
  carries the image model's text/ViT/refiner AXModel entries with paths
  relative to this bundle's `axmodels/` directory (for example
  `../../MiniMax-H3-Image-AX8860/axmodels/vit/...`).  Place the image model at
  the expected sibling location, or regenerate with `--image-link` for a
  different layout.
- The token refiner, text encoder and ViT kernels are the image model's and are
  referenced, not copied.  `axmodels/vit/attn_masked_cap*.axmodel` is the one
  ViT kernel specific to video: attention with a key mask, for keyframe grids
  whose patch count is not a multiple of 128.
- `axmodels/vae/encode_tile256.axmodel` is the official 256 px image VAE
  encoder tile.  First frames and reference images are encoded with overlapping
  tiles and blended in latent space.
- The Sol kernels take their E8M0 scales as uint8 graph inputs (same bytes).

## Sampling

Sigma values are computed from the formula in `config/sigma.json`; the video
shift is 12 and the audio shift is 3.  Four- and eight-step turbo schedules
are both accepted, with no CFG branch.  `config/presets.json` lists the frame
and latent geometry.  768p requires its Sol geometry kernels; the export
marks readiness explicitly.
""")
    packed_rows = ("text + sum(reference_rows) or cond_frames*frame_rows + 2*audio_t + latent_t*frame_rows"
                   if "ref2video" in tasks else
                   "text + cond_frames*frame_rows + 2*audio_t + latent_t*frame_rows")
    (cfg / "shapes.json").write_text(json.dumps({
        "hidden": 5376, "ffn": 14336, "heads": 56, "head_dim": 128, "layers": 50,
        "text_dim": 5120, "patch": [1, 2, 2], "audio_channels": 32,
        "packed_rows": packed_rows,
        "tier_rule": "padded-granule < used <= padded",
        "sol": {"latent_channels": 24, "hidden": 2048, "heads": 32, "head_dim": 64,
                "layers": 24, "band_rows": 4096},
        "audio": {"latent_steps_max": 200, "halo": 42, "hop": 800, "sample_rate": 32000},
    }, indent=1) + "\n")


def _place(src: Path, dst: Path) -> None:
    """Hard link when possible (same filesystem), copy otherwise."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def make_self_contained(out: Path) -> None:
    """Copy everything the bundle references outside itself into the bundle.

    Component directories named in `axdiffusion.json` (`../X/text_encoder`, ...) become `text_encoder/`, `vit/`,
    `vae/`; AXModels referenced through `../` paths in the manifest are copied under `axmodels/` at the path they
    have below the other bundle's `axmodels/`.  The result has the same layout as the image model directory and
    runs without sibling directories.
    """
    desc_path = out / "axdiffusion.json"
    desc = json.loads(desc_path.read_text())
    for name, value in list(desc["components"].items()):
        if not value.startswith("../"):
            continue
        src = (out / value).resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"component {name}: {src} does not exist; --self-contained needs the sibling bundle")
        for f in sorted(src.rglob("*")):
            if f.is_file():
                _place(f.resolve(), out / name / f.relative_to(src))
        desc["components"][name] = f"{name}/"
        print(f"[export] self-contained: {name}/ <- {src}", flush=True)
    desc_path.write_text(json.dumps(desc, indent=1) + "\n")
    man_path = out / "axmodels/manifest.json"
    man = json.loads(man_path.read_text())
    copied = 0
    for entry in man["models"]:
        f = entry["file"]
        if not f.startswith("../"):
            continue
        src = (out / "axmodels" / f).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"AXModel {f}: {src} does not exist; --self-contained needs the sibling bundle")
        local = f.split("/axmodels/", 1)[1]
        _place(src, out / "axmodels" / local)
        entry["file"] = local
        copied += 1
    man_path.write_text(json.dumps(man, indent=1) + "\n")
    print(f"[export] self-contained: {copied} AXModels copied", flush=True)
    fmt = out / "config/format.md"
    if fmt.is_file():
        text = fmt.read_text()
        a = text.find("- `text_encoder/` and `vit/` are not copied.")
        b = text.find("- `axmodels/vae/encode_tile256.axmodel`")
        if a >= 0 and b > a:
            text = (text[:a] +
                    "- `text_encoder/` and `vit/` are the same files as in the image model, and the token refiner, text\n"
                    "  encoder and ViT kernels are the image model's.  `axmodels/vit/attn_masked_cap*.axmodel` is the one\n"
                    "  ViT kernel specific to video: attention with a key mask, for image grids whose patch count is not\n"
                    "  a multiple of 128.  The directory is self-contained.\n" + text[b:])
            fmt.write_text(text)


def write_sha(out: Path) -> None:
    print("[export] SHA256SUMS", flush=True)
    files = []
    for p in sorted(out.rglob("*")):
        if p.is_symlink() or not p.is_file() or p.name == "SHA256SUMS":
            continue
        files.append((p, sha256(p)))
    with (out / "SHA256SUMS").open("w") as f:
        for p, h in files:
            f.write(f"{h}  {rel(p, out)}\n")
    print(f"[export] hashed {len(files)} files", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-root", type=Path, required=True,
                    help="directory containing weights_video/ (FL2VA) or weights_ref2va/ (Ref2VA)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights-dir", type=Path,
                    help="DiT weight bank (default: auto-detect <video-root>/weights_video or weights_ref2va)")
    ap.add_argument("--sol-weights", type=Path,
                    help="Sol MXFP8 safetensors (default: <video-root>/ref70/...)")
    ap.add_argument("--audio-weights", type=Path,
                    help="audio VAE safetensors (not needed with --reuse-kernel-model)")
    ap.add_argument("--vae-encode-tile", type=Path,
                    help="official 256 px image VAE encoder AXModel; required for FL2VA img2video")
    ap.add_argument("--extra-dit-tiers", action="append", default=[], type=Path, metavar="DIR",
                    help="extra DiT tier directory (or a parent of tier directories); repeatable")
    ap.add_argument("--vit-masked", type=Path,
                    help="directory with attn_masked_cap*.axmodel (key-masked ViT attention)")
    ap.add_argument("--image-link", default="../MiniMax-H3-Image-AX8860",
                    help="relative path from this bundle to the image model")
    ap.add_argument("--reuse-kernel-model", type=Path,
                    help="sibling FL2VA model root whose AXModels and VAE weights are referenced, not copied")
    ap.add_argument("--kernel-link",
                    help="path prefix recorded for --reuse-kernel-model (default: computed relative path)")
    ap.add_argument("--vae-link",
                    help="component path for reused VAE weights (default: computed relative path)")
    ap.add_argument("--tasks", default="auto",
                    help="comma-separated advertised tasks, or auto (Ref2VA => ref2video; FL2VA => txt2video,img2video)")
    ap.add_argument("--reference-short-edge", type=int, default=768,
                    help="Ref2VA reference-image short edge recorded in axdiffusion.json")
    ap.add_argument("--no-reference-short-edge", action="store_true",
                    help="omit reference_short_edge (FL2VA bundles)")
    ap.add_argument("--without-sol", action="store_true")
    ap.add_argument("--image-manifest", type=Path,
                    help="image-model axmodels/manifest.json whose text/ViT/refiner entries are merged")
    ap.add_argument("--no-sha", action="store_true")
    ap.add_argument("--self-contained", action="store_true",
                    help="copy the referenced sibling components and AXModels into the bundle (image-model layout)")
    a = ap.parse_args()
    v = a.video_root
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    weights = a.weights_dir or detect_weights_dir(v)
    if a.tasks == "auto":
        tasks = ["ref2video"] if weights.name == "weights_ref2va" else ["txt2video", "img2video"]
    else:
        tasks = [s.strip() for s in a.tasks.split(",") if s.strip()]
        if not tasks:
            raise SystemExit("--tasks must contain at least one task")
    if "img2video" in tasks and not a.reuse_kernel_model and not a.vae_encode_tile:
        raise SystemExit("--vae-encode-tile is required when exporting img2video")
    if a.reuse_kernel_model:
        reuse_tile = a.reuse_kernel_model / "axmodels/vae/encode_tile256.axmodel"
        if not reuse_tile.is_file():
            raise FileNotFoundError(f"FL2VA bundle has no VAE encoder tile: {reuse_tile}")
    (out / "axmodels").mkdir(parents=True, exist_ok=True)
    export_dit(weights, out)
    entries: list[dict] = []
    vae_link = ""
    if a.reuse_kernel_model:
        vae_source = reuse_kernel_model(a.reuse_kernel_model, out, a.kernel_link, entries)
        vae_link = a.vae_link or Path(os.path.relpath(vae_source, out)).as_posix()
    else:
        if not a.audio_weights:
            raise SystemExit("--audio-weights is required unless --reuse-kernel-model is used")
        sol = a.sol_weights or (v / "ref70/minimax_h3_sol_vae_mxfp8.safetensors")
        if not a.without_sol:
            export_sol(sol, out)
        bake_audio(a.audio_weights, out)
        entries = export_kernels(v, out, not a.without_sol)
        if a.vae_encode_tile:
            add_vae_encode_tile(a.vae_encode_tile, out, entries)
        add_extra_dit_tiers(a.extra_dit_tiers, out, entries)
    if a.reuse_kernel_model and a.extra_dit_tiers:
        external_axmodels = a.reuse_kernel_model / "axmodels"
        prefix = a.kernel_link or Path(os.path.relpath(external_axmodels, out / "axmodels")).as_posix()
        add_extra_dit_tiers(a.extra_dit_tiers, out, entries, external_axmodels, prefix)
    if a.vit_masked:
        add_masked_vit_attention(a.vit_masked, out, entries)
    if a.image_manifest:
        add_image_kernels(a.image_manifest, out, a.image_link, entries)
    ref_short_edge = None if a.no_reference_short_edge or "ref2video" not in tasks else a.reference_short_edge
    write_config(out, entries, a.image_link, vae_link, not a.without_sol, tasks, ref_short_edge)
    if a.self_contained:
        make_self_contained(out)
    if not a.no_sha:
        write_sha(out)
    print(f"[export] done: {out} ({len(entries)} AXModels)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
