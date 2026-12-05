#!/usr/bin/env python3
"""Composed training clips for count / interval / distance control (data augmentation).

Real recordings rarely vary call count, interval and distance in a clean, labelled way, so the model
can't learn those tags well. We cut isolated high-SNR calls out of the TRAIN-split clips and place
them back at known counts, intervals and distances over the same recording's own background, with
exact score-tag captions. Training-only material: COMPOSED_* files are derived from real recordings
but are not real observations and are never published or used as real test data.

  python -I Code/data/compose_clips.py --out Dataset/processed/composed
  -> Dataset/processed/composed/*.wav, composed.csv, Dataset/processed/tf_data/train_mix.json (= train.json + composed)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code" / "data"))
from build_clips import SPECIES, segment  # noqa: E402

SR = 44100
# per species: call family, allowed call duration (s), count range, interval range (start-to-start, s)
PLAN = {
    "roe deer": dict(call="alarm bark", dur=(0.15, 0.8), count=(1, 6), interval=(0.8, 3.5)),
    "red deer": dict(call="alarm bark", dur=(0.15, 0.8), count=(1, 6), interval=(0.8, 3.0)),
    "grey wolf": dict(call="howl", dur=(0.8, 4.0), count=(1, 3), interval=(None, None)),
}
LOWPASS = butter(4, 2500, btype="low", fs=SR, output="sos")


def fade(x: np.ndarray, ms: float = 10) -> np.ndarray:
    n = min(len(x) // 2, int(SR * ms / 1000))
    if n > 0:
        x = x.copy()
        x[:n] *= np.linspace(0, 1, n)
        x[-n:] *= np.linspace(1, 0, n)
    return x


def quiet_stretches(y: np.ndarray, events: list[dict], min_s: float = 0.6) -> list[np.ndarray]:
    """Call-free stretches (>= min_s) of a clip, RMS-normalised, for building background beds."""
    busy = np.zeros(len(y) + 1, bool)
    busy[-1] = True
    for e in events:
        busy[max(0, int((e["start"] - 0.25) * SR)): int((e["end"] + 0.25) * SR)] = True
    out, start = [], None
    for i, b in enumerate(busy):
        if not b and start is None:
            start = i
        elif b and start is not None:
            if i - start >= min_s * SR:
                seg = y[start:i]
                out.append(seg / (np.sqrt(np.mean(seg ** 2)) + 1e-9))
            start = None
    return out


def bed_from(pool: list[np.ndarray], length: int, rng: random.Random) -> np.ndarray:
    """Background bed from random 0.5-1.5 s chunks of many quiet stretches (no audible looping), unit RMS."""
    xf = int(0.05 * SR)
    out = np.zeros(length + 2 * SR)  # chunks are <= 1.5 s, so the last one always fits
    pos = 0
    while pos < length:
        seg = rng.choice(pool)
        n = min(len(seg), int(rng.uniform(0.5, 1.5) * SR))
        i = rng.randint(0, len(seg) - n)
        piece = seg[i:i + n].copy()
        piece[:xf] *= np.linspace(0, 1, xf)
        piece[-xf:] *= np.linspace(1, 0, xf)
        out[pos:pos + n] += piece
        pos += n - xf
    out = out[:length]
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "Dataset" / "processed" / "composed"))
    ap.add_argument("--n", nargs=3, type=int, default=[350, 250, 200], metavar=("ROE", "RED", "WOLF"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = pd.read_csv(ROOT / "Dataset" / "processed" / "tf_data" / "clips_captioned.csv")
    tr = cap[cap["split"] == "train"]
    rows, entries = [], []
    for (sp, plan), n_target in zip(PLAN.items(), a.n):
        cfg = SPECIES[sp]
        pool, beds = [], []  # sources with usable calls; species-wide pool of quiet stretches
        for _, r in tr[tr["species"] == sp].iterrows():
            y, sr = sf.read(ROOT / "Dataset" / "processed" / "clips" / r["clip"])
            y = y if y.ndim == 1 else y.mean(1)
            ev, _, _ = segment(y, sr, cfg["fmin"], cfg["fmax"], cfg["thr_db"], cfg["min_dur"], cfg["merge_gap"])
            qs = quiet_stretches(y, ev)
            good = [e for e in ev if plan["dur"][0] <= e["dur"] <= plan["dur"][1] and e["level_db"] >= 15]
            if good and sum(len(q) for q in qs) >= 1.0 * SR:  # bed comes from the SAME recording (consistent texture)
                pool.append((y, ev, good, r["clip"], qs))
        print(f"{sp}: {len(pool)} source clips with usable calls and >=1 s of call-free background")
        made = 0
        while made < n_target and pool:
            y, ev, good, src, qs = rng.choice(pool)
            n = rng.randint(*plan["count"])
            calls = [rng.choice(good) for _ in range(n)]
            if plan["interval"][0] is None:  # howls: gap after each howl
                ivs = [c["dur"] + rng.uniform(0.8, 2.5) for c in calls[:-1]]
            else:
                iv = rng.uniform(*plan["interval"])
                ivs = [iv * rng.uniform(0.95, 1.05) for _ in calls[:-1]]
            t0 = rng.uniform(0.4, 1.0)
            starts = [t0] + list(t0 + np.cumsum(ivs))
            total = max(3.0, starts[-1] + calls[-1]["dur"] + rng.uniform(0.5, 1.0))
            if total > 10.0:
                continue
            L = int(total * SR)
            far = rng.random() < 0.35
            # call peak sits ~22 dB (near) or ~10 dB (far) above the background RMS
            call_peak = max(np.abs(y[int(c["start"] * SR): int(c["end"] * SR)]).max() for c in calls) + 1e-9
            snr_db = rng.uniform(8, 12) if far else rng.uniform(18, 26)
            mix = bed_from(qs, L, rng) * call_peak * 10 ** (-snr_db / 20)
            for s, c in zip(starts, calls):
                piece = fade(y[int(c["start"] * SR): int(c["end"] * SR)])
                piece = piece * 10 ** (rng.uniform(-2, 2) / 20)
                if far:
                    piece = sosfilt(LOWPASS, piece)  # air absorption; the lower SNR (bed level) does the rest
                i = int(s * SR)
                mix[i:i + len(piece)] += piece[: max(0, L - i)]
            mix = mix / (np.abs(mix).max() + 1e-9) * 10 ** (-1 / 20)
            name = f"COMPOSED_{sp.replace(' ', '-')}_{made:04d}.wav"
            sf.write(out / name, mix, SR, subtype="PCM_16")
            med_iv = float(np.median(ivs)) if ivs else np.nan
            dur_c = float(np.median([c["dur"] for c in calls]))
            parts = [sp, plan["call"], f"count: {n}"]
            if n > 1:
                parts.append(f"interval: {round(med_iv * 2) / 2:.1f} s")
            parts += [f"call length: {dur_c:.1f} s", f"distance: {'far' if far else 'near'}", "background: quiet"]
            capn = " | ".join(parts)
            rows.append({"file": name, "species": sp, "count": n, "interval_s": med_iv, "call_dur_s": dur_c,
                         "distance": "far" if far else "near", "dur_s": total, "source_clip": src, "caption": capn})
            entries.append({"captions": capn, "location": f"Dataset/processed/composed/{name}", "duration": round(total, 3)})
            made += 1
        print(f"{sp}: {made} composed clips")
    pd.DataFrame(rows).to_csv(out / "composed.csv", index=False)
    tf = ROOT / "Dataset" / "processed" / "tf_data"
    train = json.load(open(tf / "train.json"))
    mix = train + entries
    rng.shuffle(mix)
    json.dump(mix, open(tf / "train_mix.json", "w"))
    print(f"train_mix.json: {len(train)} real + {len(entries)} composed = {len(mix)} entries")
    print(pd.DataFrame(rows).groupby("species")[["count", "interval_s"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
