#!/usr/bin/env python3
"""Generate a grid of SYNTHETIC animal sounds from a prompt CSV with TangoFlux.

Prompt CSV columns: id, species, call, prompt, duration  (+ any extra columns,
e.g. count / interval_s / distance, which are copied into the manifest so the
controllability evaluation knows what was requested).

Usage (on the GPU VM):
  python Code/gen/generate.py --prompts Code/gen/prompts_v0.csv --model declare-lab/TangoFlux \
      --tag v0 --seeds 0 1 2 3 4 5 --out out/pack_v0
Outputs: <out>/SYNTHETIC_<species>_<call>_<tag>_<id>_s<seed>.wav (44.1 kHz, 16-bit mono,
peak-normalised to -1 dBFS) and <out>/manifest.csv.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tf_local import generate_seeded, load_tangoflux  # noqa: E402

SR = 44100


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", default="declare-lab/TangoFlux", help="HF repo id or local export dir")
    ap.add_argument("--tag", required=True, help="model tag written into filenames, e.g. v0 / v1")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these prompt ids")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.prompts)))
    if a.only:
        rows = [r for r in rows if r["id"] in set(a.only)]
    import torch

    model = load_tangoflux(a.model)
    man_path = out / "manifest.csv"
    extra = [k for k in rows[0].keys() if k not in ("id", "species", "call", "prompt", "duration")]
    fields = ["file", "synthetic", "id", "species", "call", "prompt", "duration", "seed", "model", "tag",
              "steps", "cfg", *extra, "gen_seconds"]
    new = not man_path.exists()
    with man_path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for r in rows:
            for seed in a.seeds:
                name = f"SYNTHETIC_{slug(r['species'])}_{slug(r['call'])}_{a.tag}_{r['id']}_s{seed}.wav"
                if (out / name).exists():
                    continue
                np.random.seed(seed)
                t0 = time.time()
                # NOTE: upstream model.generate() ignores seeds (always seed 0) -> identical "variants"
                audio = generate_seeded(model, r["prompt"], steps=a.steps, duration=float(r["duration"]),
                                        guidance_scale=a.cfg, seed=seed)
                y = audio.float().cpu().numpy()
                if y.ndim == 2:  # (channels, samples) -> mono
                    y = y.mean(axis=0)
                y = y / (np.abs(y).max() + 1e-9) * 10 ** (-1 / 20)
                sf.write(out / name, y, SR, subtype="PCM_16")
                dt = time.time() - t0
                w.writerow({"file": name, "synthetic": True, "id": r["id"], "species": r["species"],
                            "call": r["call"], "prompt": r["prompt"], "duration": r["duration"], "seed": seed,
                            "model": a.model, "tag": a.tag, "steps": a.steps, "cfg": a.cfg,
                            **{k: r.get(k, "") for k in extra}, "gen_seconds": round(dt, 2)})
                fh.flush()
                print(f"{name}  ({dt:.1f}s)")


if __name__ == "__main__":
    main()
