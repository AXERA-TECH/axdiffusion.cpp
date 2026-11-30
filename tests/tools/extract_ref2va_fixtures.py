#!/usr/bin/env python3
"""Extract compact host-test fixtures from the Ref2VA C/D/E goldens.

The full golden bundles are hundreds of MiB.  This script keeps every tensor
that is cheap and compares exactly, and samples only the large repeated
tensors (ViT patches and target noise).  Source images and golden prepared
images are stored as PNG so the C++ LANCZOS path can be byte-compared.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer


CASES = {
    "c": {
        "golden": "ref2va_c_480p3_se768",
        "sources": ["source_frame.png"],
        "source_names": ["c_source.png"],
        "prepared_names": ["c_prepared.png"],
    },
    "d": {
        "golden": "ref2va_d_480p5_se768",
        "sources": ["t2i_1024.png"],
        "source_names": ["d_source.png"],
        "prepared_names": ["d_prepared.png"],
    },
    "e": {
        "golden": "ref2va_e_480p3_se768",
        "sources": [
            "source_frame.png",
            "t2i_1024.png",
        ],
        "source_names": ["c_source.png", "d_source.png"],
        "prepared_names": ["c_prepared.png", "d_prepared.png"],
    },
}


def sampled_indices(n: int, count: int = 16) -> list[int]:
    if n <= count:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (count - 1))) for i in range(count)})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden-root", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path,
                    default=Path("tokenizer.json"),
                    help="Qwen tokenizer.json used only to record prompt/label ids in the fixture")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(a.tokenizer))

    shared = torch.load(a.weights / "shared.pt", map_location="cpu", weights_only=True, mmap=True)
    t_table = shared["adaln_t_table"].float().contiguous()

    for name, spec in CASES.items():
        golden = a.golden_root / spec["golden"]
        with safe_open(str(golden / "inputs.safetensors"), framework="pt", device="cpu") as f:
            sizes = f.get_tensor("reference_image_sizes_hw").to(torch.int32)
            rows = f.get_tensor("reference_image_rows").to(torch.int32)
            ids = f.get_tensor("input_ids").long()
            tags = f.get_tensor("token_tags").long()
            grids = f.get_tensor("image_grid_thw").long()
            pixel_values = f.get_tensor("pixel_values").float()
            cond = f.get_tensor("reference_condition_rows_noisy").float()
            video_sigmas = f.get_tensor("video_sigmas").float()
            audio_sigmas = f.get_tensor("audio_sigmas").float()
            audio_noise = f.get_tensor("initial_audio_noise_rows").float()
            noise_raw = f.get_tensor("initial_video_noise_raw").float().flatten()
            noise_rows = f.get_tensor("initial_video_noise_rows").float()
            prepared = [f.get_tensor(f"prepared_image_{i}_uint8").numpy() for i in range(len(sizes))]
            latents = [f.get_tensor(f"reference_{i}_latent_normalized").float() for i in range(len(sizes))]
        with safe_open(str(golden / "schedule.safetensors"), framework="pt", device="cpu") as f:
            layout = f.get_tensor("layout").to(torch.int32)
            padded = f.get_tensor("padded").long()
            used = int(f.get_tensor("used").item())
            positions = f.get_tensor("position_grid_fp64")[:used].double().contiguous()
            reference_blocks = f.get_tensor("reference_blocks").to(torch.int32)
        with safe_open(str(golden / "step_00.safetensors"), framework="pt", device="cpu") as f:
            combined = f.get_tensor("combined_indices").to(torch.int32)
            inverse = f.get_tensor("inverse_indices").to(torch.int32)
            unique_t = f.get_tensor("unique_timesteps").float()
            adaln = f.get_tensor("adaln_input").to(torch.bfloat16)

        prompt = (golden / "prompt.txt").read_text(encoding="utf-8").strip()
        prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
        tensors: dict[str, torch.Tensor] = {
            "reference_image_sizes_hw": sizes,
            "prompt_ids": torch.tensor(prompt_ids, dtype=torch.int64),
            "reference_image_rows": rows,
            "input_ids": ids,
            "token_tags": tags,
            "image_grid_thw": grids,
            "layout": layout,
            "padded": padded.reshape(()),
            "reference_blocks": reference_blocks,
            "positions_used": positions,
            "reference_condition_rows_noisy": cond,
            "video_sigmas": video_sigmas,
            "audio_sigmas": audio_sigmas,
            "initial_audio_noise_rows": audio_noise,
            "step00_combined_indices": combined,
            "step00_inverse_indices": inverse,
            "step00_unique_timesteps": unique_t,
            "step00_adaln_input": adaln,
            "adaln_t_table": t_table,
            "final_row_starts": torch.tensor(
                [int(layout[0] + layout[1]), int(layout[0] + layout[1] + layout[2])], dtype=torch.int32
            ),
        }
        for i, (h, w) in enumerate(sizes.tolist()):
            lh, lw = h // 16, w // 16
            tensors[f"reference_{i}_latent"] = latents[i].contiguous()

        raw_idx = sampled_indices(int(noise_raw.numel()), 32)
        tensors["video_noise_raw_sample_indices"] = torch.tensor(raw_idx, dtype=torch.int64)
        tensors["video_noise_raw_sample_values"] = noise_raw[raw_idx].contiguous()
        row_idx = sampled_indices(int(noise_rows.shape[0]), 16)
        tensors["video_noise_row_sample_indices"] = torch.tensor(row_idx, dtype=torch.int32)
        tensors["video_noise_row_sample_values"] = noise_rows[row_idx].contiguous()

        cursor = 0
        for i, grid in enumerate(grids.tolist()):
            # pixel_values has one row per ViT patch (grid_t*grid_h*grid_w),
            # not per merged image token (that is grid.prod()/(merge*merge)).
            count = int(grid[0] * grid[1] * grid[2])
            img_rows = pixel_values[cursor:cursor + count]
            cursor += count
            idx = sampled_indices(count, 16)
            tensors[f"reference_{i}_vit_sample_rows"] = torch.tensor(idx, dtype=torch.int32)
            tensors[f"reference_{i}_vit_sample_values"] = img_rows[idx].contiguous()

            label_ids = tok.encode(f"<Picture {i + 1}>: ", add_special_tokens=False).ids
            tensors[f"reference_{i}_label_ids"] = torch.tensor(label_ids, dtype=torch.int64)

            h, w = sizes[i].tolist()
            image = Image.fromarray(prepared[i], "RGB")
            assert image.size == (w, h)
            image.save(a.out / spec["prepared_names"][i], optimize=True, compress_level=9)
        assert cursor == pixel_values.shape[0]

        for src, dst in zip(spec["sources"], spec["source_names"]):
            shutil.copyfile(src, a.out / dst)
        fixture = a.out / f"ref2va_{name}.safetensors"
        save_file(tensors, str(fixture))
        print(f"[fixture] {name}: {fixture.stat().st_size / 1048576:.2f} MiB, {len(tensors)} tensors")
    files = sorted({p for p in a.out.iterdir() if p.is_file()})
    total = sum(p.stat().st_size for p in files)
    for p in files:
        if p.stat().st_size > 2 * 1024 * 1024:
            raise SystemExit(f"{p}: {p.stat().st_size} bytes exceeds the 2 MiB fixture limit")
    if total > 10 * 1024 * 1024:
        raise SystemExit(f"fixture directory is {total} bytes, over the 10 MiB limit")
    print(f"[fixture] total: {total / 1048576:.2f} MiB in {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
