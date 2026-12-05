#!/usr/bin/env python3
"""Turn an accelerate `save_state` folder from TangoFlux train.py into an inference folder.

train.py prepares (vae, model, ...) in that order, so save_state writes the VAE as
model.safetensors and the TangoFlux model as model_1.safetensors. Inference expects
{tangoflux.safetensors, vae.safetensors, config.json}.

  python Code/gen/export_ckpt.py ~/work/runs/ft1/best ~/work/ckpt/tangoflux_base ~/work/ckpt/ft1_best
"""
import json
import os
import shutil
import sys
from pathlib import Path

from safetensors import safe_open


def keys(p: Path) -> set[str]:
    with safe_open(str(p), "pt") as f:
        return set(f.keys())


def main() -> None:
    state, base, out = (Path(x).expanduser() for x in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    base_keys = keys(base / "tangoflux.safetensors")
    cand = sorted(state.glob("model*.safetensors"))
    best, best_overlap = None, -1
    for c in cand:  # pick the file whose keys match the TangoFlux model (robust to prepare order)
        ov = len(keys(c) & base_keys)
        print(f"{c.name}: {ov}/{len(base_keys)} keys overlap")
        if ov > best_overlap:
            best, best_overlap = c, ov
    assert best is not None and best_overlap > 0.9 * len(base_keys), "no matching TangoFlux weights found"
    dst = out / "tangoflux.safetensors"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.link(best, dst) if best.stat().st_dev == out.stat().st_dev else shutil.copy2(best, dst)
    for f in ("vae.safetensors", "config.json"):
        if not (out / f).exists():
            shutil.copy2(base / f, out / f)
    json.dump({"from_state": str(state), "weights": best.name}, open(out / "export_info.json", "w"))
    print(f"exported {best} -> {out}")


if __name__ == "__main__":
    main()
