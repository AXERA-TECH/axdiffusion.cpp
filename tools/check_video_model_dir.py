#!/usr/bin/env python3
"""Inspect a MiniMax-H3 video axdiffusion model directory without loading weights."""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    root: Path = a.root

    desc = json.loads((root / "axdiffusion.json").read_text())
    print("arch", desc["arch"], "tasks", desc["tasks"])
    print("components", desc.get("components", {}))

    models = json.loads((root / "axmodels/manifest.json").read_text())["models"]
    print("manifest entries", len(models))
    print("purposes", dict(sorted(collections.Counter(e.get("purpose") for e in models).items())))

    external = [e for e in models if e.get("file", "").startswith("../../")]
    missing = [e for e in external if not (root / "axmodels" / e["file"]).exists()]
    print("external entries", len(external), "missing", len(missing))
    for e in missing:
        print("MISSING", os.path.normpath(root / "axmodels" / e["file"]))

    local = sum(1 for _, _, files in os.walk(root / "axmodels") for f in files if f != "manifest.json")
    print("local axmodels files", local)

    presets = json.loads((root / "config/presets.json").read_text())["presets"]
    print("presets", [(p["name"], p["sol_ready"]) for p in presets])

    sums = [line for line in (root / "SHA256SUMS").read_text().splitlines() if line.strip()]
    sha_missing = sum(1 for line in sums if not (root / line.split("  ", 1)[1]).exists())
    print("sha lines", len(sums), "sha missing", sha_missing)

    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    print("total model bytes", total)
    return 0 if not sha_missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
