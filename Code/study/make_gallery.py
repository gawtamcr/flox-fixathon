#!/usr/bin/env python3
"""Rebuild ONLY the gallery folder of the study app (stimuli untouched): one row per identical request,
three model columns (zero-shot | fine-tuned | fine-tuned + real ambience), 2 seeds per cell (0 and 1, not cherry-picked).

Rows come from the control grid: zero-shot got the plain-English version of each request
(prompts_ctrl_natural.csv), the fine-tuned model the score tags (prompts_ctrl_score.csv), same ids.

  python -I Code/study/make_gallery.py --out Dataset/processed/space   # run after make_study.py
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "Dataset" / "processed"
COLS = [("zs", "ctrl_v0s"), ("ft", "ctrl_v1e10s"), ("amb", "ctrl_v1e10s_amb")]
CALL = {"roe deer": ("bark", "barks"), "grey wolf": ("howl", "howls")}


def request(r) -> str:
    one, many = CALL.get(r["species"], ("call", "calls"))
    s = f"{int(r['count'])} {one if int(r['count']) == 1 else many}"
    if pd.notna(r.get("interval")) and str(r.get("interval")) not in ("", "nan") and int(r["count"]) > 1:
        s += f" · {float(r['interval']):g} s apart"
    return s + f" · {r['distance']}"


def copy_trim(src: Path, dst: Path) -> None:
    y, sr = sf.read(src)
    nz = np.flatnonzero(np.abs(y) > 1e-3)
    if len(nz):
        y = y[: min(len(y), nz[-1] + int(0.3 * sr))]
    sf.write(dst, y, sr, subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P / "space"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    gal = Path(a.out) / "gallery"
    shutil.rmtree(gal, ignore_errors=True)
    gal.mkdir(parents=True)
    rows = []
    for key, d in COLS:
        m = pd.read_csv(P / d / "manifest.csv")
        for _, r in m[m["seed"].isin(a.seeds)].iterrows():
            copy_trim(P / d / r["file"], gal / r["file"])
            rows.append({"kind": "audio", "id": r["id"], "species": r["species"], "request": request(r), "column": key,
                         "seed": int(r["seed"]), "prompt": r["prompt"], "file": r["file"]})
    figs = [("ctrl_v0s.png", "Requested vs detected call count: zero-shot"),
            ("ctrl_v1e10s.png", "Requested vs detected call count: fine-tuned"),
            ("acoustics_real_vs_gen.png", "Background noise: generated vs real recordings")]
    for f, title in figs:
        if (ROOT / "Files" / "figures" / f).exists():
            shutil.copy2(ROOT / "Files" / "figures" / f, gal / f)
            rows.append({"kind": "figure", "id": "", "species": "", "request": "", "column": "", "seed": "",
                         "prompt": title, "file": f})
    df = pd.DataFrame(rows)
    df.to_csv(gal / "gallery.csv", index=False)
    print(df[df["kind"] == "audio"].groupby(["species", "column"]).size().to_string())
    print(f"{len(df)} rows -> {gal}")


if __name__ == "__main__":
    main()
