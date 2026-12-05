#!/usr/bin/env python3
"""Energy-based call segmentation + acoustic descriptors for a folder of WAVs.

These descriptors are candidate *control tags* derived from the audio itself
(no human labels needed): number of calls, call duration, inter-call interval,
peak/centroid frequency, pitch, loudness, SNR.

Usage:
  python Code/analysis/segment_calls.py Dataset/raw/inat_api/capreolus_capreolus \
      --out Dataset/processed/roe_deer --fmin 300 --fmax 6000 --montage 16
Outputs: <out>/events.csv (one row per detected call), <out>/files.csv (one row per file),
         <out>/montage.png (spectrograms with detected calls marked).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd


def segment(y: np.ndarray, sr: int, fmin: float, fmax: float, thr_db: float,
            min_dur: float, merge_gap: float, hop: int = 256, n_fft: int = 1024):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (freqs >= fmin) & (freqs <= fmax)
    e_db = 10 * np.log10(S[band].sum(axis=0) + 1e-12)
    floor = np.percentile(e_db, 20)
    active = e_db > floor + thr_db
    t = librosa.frames_to_time(np.arange(len(e_db)), sr=sr, hop_length=hop)
    # contiguous runs
    ev, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            ev.append([start, i])
            start = None
    if start is not None:
        ev.append([start, len(active)])
    # merge short gaps, drop very short blips
    merged = []
    for s, e in ev:
        if merged and (t[s] - t[merged[-1][1] - 1]) < merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        dur = t[e - 1] - t[s] + hop / sr
        if dur < min_dur:
            continue
        seg = S[:, s:e]
        spec = seg[band].mean(axis=1)
        peak_f = freqs[band][np.argmax(spec)]
        centroid = float((freqs[band] * spec).sum() / (spec.sum() + 1e-12))
        a0, a1 = s * hop, min(len(y), e * hop + n_fft)
        f0 = np.nan
        if a1 - a0 > 2048:
            try:
                f0s = librosa.yin(y[a0:a1], fmin=max(60, fmin / 4), fmax=min(4000, sr / 4), sr=sr, frame_length=2048)
                f0 = float(np.nanmedian(f0s))
            except Exception:  # noqa: BLE001
                pass
        out.append({"start": float(t[s]), "end": float(t[s] + dur), "dur": float(dur),
                    "peak_hz": float(peak_f), "centroid_hz": centroid, "f0_hz": f0,
                    "level_db": float(e_db[s:e].max() - floor)})
    snr = float(np.percentile(e_db, 99) - floor)
    return out, snr, (S, freqs, t, band)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("indir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--fmin", type=float, default=300)
    ap.add_argument("--fmax", type=float, default=6000)
    ap.add_argument("--thr-db", type=float, default=12, help="dB above the 20th-percentile noise floor")
    ap.add_argument("--min-dur", type=float, default=0.05)
    ap.add_argument("--merge-gap", type=float, default=0.08)
    ap.add_argument("--bout-gap", type=float, default=3.0, help="calls closer than this form one bout")
    ap.add_argument("--montage", type=int, default=0, help="plot spectrograms for the first N files")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wavs = sorted(Path(a.indir).glob("*.wav"))
    events, files, plots = [], [], []
    for w in wavs:
        y, sr = librosa.load(w, sr=a.sr, mono=True)
        ev, snr, spec = segment(y, sr, a.fmin, a.fmax, a.thr_db, a.min_dur, a.merge_gap)
        starts = np.array([e["start"] for e in ev])
        ici = np.diff(starts) if len(starts) > 1 else np.array([])
        bouts = 1 + int((ici > a.bout_gap).sum()) if len(ev) else 0
        for e in ev:
            events.append({"file": w.name, **e})
        files.append({"file": w.name, "dur_s": len(y) / sr, "n_calls": len(ev), "n_bouts": bouts,
                      "median_ici_s": float(np.median(ici[ici <= a.bout_gap])) if (ici <= a.bout_gap).any() else np.nan,
                      "median_call_dur_s": float(np.median([e["dur"] for e in ev])) if ev else np.nan,
                      "median_peak_hz": float(np.median([e["peak_hz"] for e in ev])) if ev else np.nan,
                      "snr_db": snr})
        if len(plots) < a.montage:
            plots.append((w.name, spec, ev))
    pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    fdf = pd.DataFrame(files)
    fdf.to_csv(out / "files.csv", index=False)
    print(fdf.describe().round(2).to_string())

    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(plots)
        fig, axes = plt.subplots(n, 1, figsize=(14, 1.6 * n), squeeze=False)
        for ax, (name, (S, freqs, t, band), ev) in zip(axes[:, 0], plots):
            keep = freqs <= 8000
            tmax = min(t[-1], 30.0)
            cols = t <= tmax
            ax.imshow(10 * np.log10(S[keep][:, cols] + 1e-10), origin="lower", aspect="auto", cmap="magma",
                      extent=[0, tmax, 0, freqs[keep][-1] / 1000])
            for e in ev:
                if e["start"] < tmax:
                    ax.axvspan(e["start"], min(e["end"], tmax), color="cyan", alpha=0.25)
            ax.set_ylabel("kHz", fontsize=7)
            ax.set_title(f"{name}  ({len(ev)} calls detected; first {tmax:.0f}s shown)", fontsize=8, loc="left")
            ax.tick_params(labelsize=6)
        fig.tight_layout()
        fig.savefig(out / "montage.png", dpi=80)
        print(f"montage → {out / 'montage.png'}")


if __name__ == "__main__":
    main()
