#!/usr/bin/env python3
"""Controllability: does the generated audio obey the prompt?

Re-detects calls in SYNTHETIC clips with the same detector used to caption the training data
(Code/data/build_clips.SPECIES + segment_calls.segment) and compares with what was requested
(count / interval / distance columns in generate.py's manifest.csv).

  python -I Code/eval/controllability.py --gen out/ctrl_v1 --label "fine-tuned (v1)" --fig Files/figures/ctrl_v1.png
Writes <gen>/controllability.csv and prints exact / ±1 count accuracy, interval error, near-vs-far level gap.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code" / "data"))
from build_clips import SPECIES, segment  # noqa: E402


def measure(path: Path, species: str) -> dict:
    cfg = SPECIES[species]
    y, sr = librosa.load(path, sr=22050, mono=True)
    nz = np.flatnonzero(np.abs(y) > 1e-3)  # generated clips end in digital silence: drop it so the
    if len(nz):                             # noise floor isn't -120 dB (inflates levels and detections)
        y = y[: nz[-1] + int(0.3 * sr)]
    ev, snr, _ = segment(y, sr, cfg["fmin"], cfg["fmax"], cfg["thr_db"], cfg["min_dur"], cfg["merge_gap"])
    starts = np.array([e["start"] for e in ev])
    ici = np.diff(starts)
    return {"det_count": len(ev), "det_interval": float(np.median(ici)) if len(ici) else np.nan,
            "det_level_db": float(max((e["level_db"] for e in ev), default=np.nan)), "det_snr_db": snr,
            "det_call_dur": float(np.median([e["dur"] for e in ev])) if ev else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="folder with SYNTHETIC wavs + manifest.csv")
    ap.add_argument("--label", default="")
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    gen = Path(a.gen)
    man = pd.read_csv(gen / "manifest.csv")
    rows = [dict(r, **measure(gen / r["file"], r["species"])) for _, r in man.iterrows()]
    df = pd.DataFrame(rows)
    df.to_csv(gen / "controllability.csv", index=False)

    c = df.dropna(subset=["count"]).copy()
    c["count"] = c["count"].astype(int)
    c["err"] = c["det_count"] - c["count"]
    print(f"== {a.label}  count adherence")
    print(c.groupby("species").apply(lambda g: pd.Series({
        "n": len(g), "exact": (g["err"] == 0).mean(), "within_1": (g["err"].abs() <= 1).mean(),
        "mae": g["err"].abs().mean(), "corr": np.corrcoef(g["count"], g["det_count"])[0, 1] if g["count"].nunique() > 1 else np.nan,
    })).round(3).to_string())
    iv = df.dropna(subset=["interval", "det_interval"])
    if len(iv):
        iv = iv[iv["interval"].astype(str) != ""]
        print("interval requested vs measured (median):")
        print(iv.groupby("interval")["det_interval"].median().round(2).to_string())
    if "distance" in df:
        print("level by requested distance (dB above floor, median):")
        print(df.groupby(["species", "distance"])["det_level_db"].median().round(1).to_string())

    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sp = [s for s in c["species"].unique()]
        fig, axes = plt.subplots(1, len(sp), figsize=(4.2 * len(sp), 3.8), squeeze=False)
        for ax, s in zip(axes[0], sp):
            g = c[c["species"] == s]
            req = sorted(g["count"].unique())
            det_max = int(max(g["det_count"].max(), max(req))) + 1
            M = np.zeros((det_max + 1, len(req)))
            for j, r in enumerate(req):
                vals = g.loc[g["count"] == r, "det_count"].clip(upper=det_max)
                for v in vals:
                    M[int(v), j] += 1
                M[:, j] /= max(1, len(vals))
            ax.imshow(M, origin="lower", cmap="Greens", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(req)), [str(r) for r in req])
            ax.set_xlabel("requested count (prompt)")
            ax.set_ylabel("detected count (generated audio)")
            for j, r in enumerate(req):
                ax.plot([j - 0.4, j + 0.4], [r, r], color="k", lw=1)
            ax.set_title(f"{s}: {a.label}\nexact {(g['err'] == 0).mean():.0%} · ±1 {(g['err'].abs() <= 1).mean():.0%}", fontsize=9)
        fig.suptitle("SYNTHETIC audio: prompt → generated call count", fontsize=10)
        fig.tight_layout()
        Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.fig, dpi=130)
        print(f"figure → {a.fig}")


if __name__ == "__main__":
    main()
