#!/usr/bin/env python3
"""Add the low-memory files and the two-stage 5 s and 15 s presets to an exported MiniMax-H3 video model directory.

The staged directory has the layout the model directory gets:

    dit_fp8/                FP8 DiT pack for low memory mode (shared.pt, meta.json, blocks/blockN.pt)
    refine/                 stage15.safetensors (x2 latent upscaler + H3->LTX adapter), ltx_dit/ (LTX-2.5 refiner),
                            ltx_prompt.safetensors, ltx_vae.safetensors (decoder), ltx_vae_encoder.safetensors
    axmodels/<set>/         kernels: dit_stream, refine15, ltxdit, ltxvae, ltxenc
    manifest_add.json       their manifest entries (file paths relative to axmodels/)

usage: add_two_stage.py --model MiniMax-H3-AX8860 --staged DIR
Files are hard-linked when the two directories share a filesystem.  SHA256SUMS is updated for the files that changed.
"""
import argparse, hashlib, json, os, shutil
from pathlib import Path

PRESETS = [
    {"name": "768p/16:9/5s/two-stage", "width": 672, "height": 384, "aspect_ratio": "16:9", "duration_seconds": 5,
     "frame_count": 124, "latent": [37, 24, 42], "audio_t": 207, "sol_ready": False, "refined": True,
     "output": [1344, 768], "refine_sigmas": [0.725, 0.421875, 0.0]},
    {"name": "768p/16:9/15s", "width": 672, "height": 384, "aspect_ratio": "16:9", "duration_seconds": 15,
     "frame_count": 362, "latent": [107, 24, 42], "audio_t": 603, "sol_ready": False, "refined": True,
     "output": [1344, 768]},
]
OLD_NAMES = ("768p/16:9/5s/two-stage", "768p/16:9/15s")
FORMAT = """
## Low memory mode and the two-stage presets

These files are used only with `--memory low`; a resident process ignores them.

- `dit_fp8/` is the FP8 DiT (block FP8 weights, BF16 LoRA) whose 50 blocks are streamed from disk through the
  fixed 512-row kernels in `axmodels/dit_stream/`.
- `768p/16:9/15s` runs in two stages.  Stage 1 is the H3 DiT on a 672x384 canvas.  `refine/stage15.safetensors`
  (x2 latent upscaler, H3-to-LTX adapter; kernels `axmodels/refine15/`) turns its latent into an LTX-2.5 latent,
  `refine/ltx_dit/` (48 LTX-2.5 blocks, block FP8, streamed; kernels `axmodels/ltxdit/`) refines it in 3 steps
  with the fixed prompt in `refine/ltx_prompt.safetensors`, and `refine/ltx_vae.safetensors` (kernels
  `axmodels/ltxvae/`) decodes the 1344x768 video.  For image-to-video, `refine/ltx_vae_encoder.safetensors`
  (kernels `axmodels/ltxenc/`) encodes the first frame at 1344x768 as the refiner's fixed first latent frame.
- `768p/16:9/5s/two-stage` is the same flow for a 5 s 1344x768 video.  Its refiner starts at a lower noise level
  (`refine_sigmas` 0.725, 0.421875, 0: 2 steps), which keeps the stage 1 subjects intact.  In low memory mode a
  1344x768 5 s request uses it; a resident process makes that size with the single-stage `768p/16:9/5s` preset.
"""
SETS = ("dit_stream/", "refine15/", "ltxdit/", "ltxvae/", "ltxenc/")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--staged", type=Path, required=True)
    a = ap.parse_args()
    out, src = a.model, a.staged
    add = json.loads((src / "manifest_add.json").read_text())
    for e in add:
        if not e["file"].startswith(SETS) or not (src / "axmodels" / e["file"]).is_file():
            raise SystemExit(f"bad or missing kernel {e['file']}")
    changed = []
    for top in ("dit_fp8", "refine", *("axmodels/" + s.rstrip("/") for s in SETS)):
        for f in sorted((src / top).rglob("*")):
            if f.is_file():
                rel = f.relative_to(src)
                place(f, out / rel)
                changed.append(str(rel))
    for need in ("dit_fp8/shared.pt", "refine/stage15.safetensors", "refine/ltx_dit/shared.safetensors",
                 "refine/ltx_prompt.safetensors", "refine/ltx_vae.safetensors", "refine/ltx_vae_encoder.safetensors"):
        if not (out / need).is_file():
            raise SystemExit(f"staged directory lacks {need}")
    man_path = out / "axmodels/manifest.json"
    man = json.loads(man_path.read_text())
    man["models"] = [e for e in man["models"] if not e["file"].startswith(SETS)] + add
    man_path.write_text(json.dumps(man, indent=1) + "\n")
    pre_path = out / "config/presets.json"
    pre = json.loads(pre_path.read_text())
    pre["presets"] = [p for p in pre["presets"] if p["name"] not in OLD_NAMES] + PRESETS
    pre_path.write_text(json.dumps(pre, indent=1) + "\n")
    fmt = out / "config/format.md"
    text = fmt.read_text()
    cut = min((i for i in (text.find("\n## Low memory mode and the two-stage 15 s preset"),
                            text.find("\n## Low memory mode and the two-stage presets")) if i >= 0), default=-1)
    fmt.write_text((text if cut < 0 else text[:cut]).rstrip("\n") + "\n" + FORMAT)
    changed += ["axmodels/manifest.json", "config/presets.json", "config/format.md"]
    sums_path = out / "SHA256SUMS"
    sums = {}
    for line in sums_path.read_text().splitlines():
        h, name = line.split("  ", 1)
        sums[name] = h
    for i, name in enumerate(sorted(set(changed))):
        sums[name] = sha256(out / name)
        if i % 50 == 0:
            print(f"[two-stage] hashed {i + 1}/{len(set(changed))}", flush=True)
    stale = [n for n in sums if not (out / n).is_file()]
    if stale:
        raise SystemExit(f"SHA256SUMS lists missing files: {stale[:5]}")
    sums_path.write_text("".join(f"{sums[n]}  {n}\n" for n in sorted(sums)))
    print(f"[two-stage] {len(add)} kernels, {len(changed)} files placed; manifest {len(man['models'])} entries, "
          f"{len(pre['presets'])} presets, SHA256SUMS {len(sums)} lines", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
