#!/usr/bin/env python3
"""Compare acoustic characteristics of generated vs real recordings (the organisers' tip).

Per clip (trailing digital silence trimmed, peak-normalised):
  peak-to-floor  loudest 50 ms frame minus the 10th-percentile frame (dB): how far calls stand out of the background
  background     Welch spectrum of the quietest 20 % of frames (dB re full scale), and its spectral centroid (Hz)
Sets: real held-out recordings (val/test) vs generated folders (species parsed from SYNTHETIC_<species>_...).

  python -I Code/eval/acoustics.py --set "zero-shot=Dataset/processed/ctrl_v0s" \
      --set "fine-tuned=Dataset/processed/pack_v1" --set "fine-tuned + ambience=Dataset/processed/pack_v1_amb" \
      --fig Files/figures/acoustics_real_vs_gen.png --csv Files/figures/acoustics_real_vs_gen.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[2]
REAL_INK = "#222222"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4 (fixed order)
FREQS = np.geomspace(100, 16000, 60)


def measure(path: Path) -> dict:
    y, sr = sf.read(path)
    y = y if y.ndim == 1 else y.mean(1)
    nz = np.flatnonzero(np.abs(y) > 1e-3)
    y = y[: nz[-1] + 1] if len(nz) else y
    y = y / (np.abs(y).max() + 1e-9)
    n = int(0.05 * sr)
    fr = y[: len(y) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-10)
    q = fr[db <= np.percentile(db, 20)].ravel()
    f, P = welch(q, sr, nperseg=2048)
    spec = np.interp(FREQS, f, 10 * np.log10(P + 1e-20))
    return {"peak_to_floor_db": float(db.max() - np.percentile(db, 10)),
            "bg_centroid_hz": float((f * P).sum() / (P.sum() + 1e-20)), "spec": spec}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], help="label=folder of SYNTHETIC wavs (max 4)")
    ap.add_argument("--species", nargs="+", default=["roe deer", "grey wolf"])
    ap.add_argument("--n-real", type=int, default=80)
    ap.add_argument("--fig", default=None)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    cap = pd.read_csv(ROOT / "Dataset" / "processed" / "tf_data" / "clips_captioned.csv")
    rows = []
    for sp in a.species:
        real = cap[(cap["split"] != "train") & (cap["species"] == sp)]["clip"].head(a.n_real)
        for c in real:
            rows.append({"set": "real recordings", "species": sp, **measure(ROOT / "Dataset" / "processed" / "clips" / c)})
        for spec in a.set:
            label, folder = spec.split("=", 1)
            slug = sp.replace(" ", "-")
            for f in sorted(Path(folder).glob(f"SYNTHETIC_{slug}_*.wav")):
                rows.append({"set": label, "species": sp, **measure(f)})
    df = pd.DataFrame(rows)
    order = ["real recordings"] + [s.split("=", 1)[0] for s in a.set]
    tab = df.groupby(["species", "set"], sort=False).agg(
        n=("peak_to_floor_db", "size"), peak_to_floor_db=("peak_to_floor_db", "median"),
        bg_centroid_hz=("bg_centroid_hz", "median")).round(1).reset_index()
    print(tab.to_string(index=False))
    if a.csv:
        tab.to_csv(a.csv, index=False)
    if not a.fig:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"real recordings": REAL_INK, **{s: SERIES[i] for i, s in enumerate(order[1:])}}
    fig, axes = plt.subplots(len(a.species), 2, figsize=(12, 3.6 * len(a.species)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.3]})
    for i, sp in enumerate(a.species):
        d = df[df["species"] == sp]
        ax = axes[i, 0]
        labels = [s for s in order if (d["set"] == s).any()]
        data = [d[d["set"] == s]["peak_to_floor_db"].values for s in labels]
        bp = ax.boxplot(data, vert=False, widths=0.45, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", linewidth=2))
        for patch, s in zip(bp["boxes"], labels):
            patch.set_facecolor(colors[s])
            patch.set_edgecolor(colors[s])
        for k, s in enumerate(labels):
            ax.text(np.percentile(data[k], 75) + 0.8, k + 1, f"median {np.median(data[k]):.0f} dB", ha="left", va="center",
                    fontsize=8, color="#444")
        ax.set_yticks(range(1, len(labels) + 1))
        ax.set_yticklabels([s + ("" if s == "real recordings" else "  (SYNTHETIC)") for s in labels], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("peak-to-floor (dB): how far calls stand out of the background")
        ax.set_title(f"{sp}: background level", loc="left", fontsize=11)
        ax = axes[i, 1]
        for s in labels:
            S = np.stack(d[d["set"] == s]["spec"].values)
            ax.plot(FREQS, np.median(S, 0), color=colors[s], linewidth=3 if s == "real recordings" else 2,
                    label=f"{s} (centroid {np.median(d[d['set'] == s]['bg_centroid_hz']) / 1000:.1f} kHz)")
        ax.set_xscale("log")
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("background level (dB re peak)")
        ax.set_title(f"{sp}: background spectrum (quietest 20 % of each clip)", loc="left", fontsize=11)
        ax.legend(fontsize=8, frameon=False)
        for a_ in axes[i]:
            a_.spines[["top", "right"]].set_visible(False)
            a_.grid(alpha=0.25, linewidth=0.6)
    fig.suptitle("Generated (SYNTHETIC) vs real field recordings: background noise", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(a.fig, dpi=150)
    print(f"figure -> {a.fig}")


if __name__ == "__main__":
    main()
