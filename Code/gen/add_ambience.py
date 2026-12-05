#!/usr/bin/env python3
"""Mix real field ambience under generated calls, so they sit in a real-sounding background.

Why: measured on roe deer, the fine-tuned model already matches the real noise LEVEL (peak-to-floor
~24 vs 25 dB) but its background is hissier (spectral centroid 2.4 vs 1.1 kHz), and our denoised
Flox pack was ~13 dB cleaner than real recordings.

How (per generated clip):
  1. trim the trailing digital silence; for species whose generated background is hissier than real
     (--replace-species, measured with Code/eval/acoustics.py), gate out that hiss (make_pack.denoise) so the
     real ambience becomes the background instead of sitting under it;
  2. pick ONE real TRAIN-split recording of the same species (never the held-out clips used in the
     listening test; no human voices / traffic by BioLingual) and build a bed from its own call-free
     stretches (reuses compose_clips.quiet_stretches / bed_from: consistent texture, no looping);
  3. give each clip a target peak-to-floor level drawn from the real recordings of that species, rank-matched
     (cleanest clip gets the cleanest target) so the mixed set reproduces the real level distribution; add
     the bed at the power that reaches it (calibrated on the mix), never more than 6 dB under the clip's own
     floor, so the real texture is always there;
  4. peak-normalise to -1 dBFS (as the real clips) and write SYNTHETIC_<name>_amb.wav.
The output is still SYNTHETIC (generated call + real background); the bed source is credited per file.

  python -I Code/gen/add_ambience.py --gen Dataset/processed/pack_v1 --out Dataset/processed/pack_v1_amb
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code" / "data"))
from build_clips import SPECIES, segment  # noqa: E402
from compose_clips import bed_from, quiet_stretches  # noqa: E402

sys.path.insert(0, str(ROOT / "Code" / "gen"))
from make_pack import denoise  # noqa: E402

SR = 44100


def frame_db(y: np.ndarray, sr: int = SR, win: float = 0.05) -> np.ndarray:
    n = int(win * sr)
    fr = y[: len(y) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-10)


def peak_to_floor(y: np.ndarray) -> tuple[float, float, float]:
    db = frame_db(y)
    return float(db.max() - np.percentile(db, 10)), float(db.max()), float(np.percentile(db, 10))


def trim_tail(y: np.ndarray, keep: float = 0.05) -> np.ndarray:
    nz = np.flatnonzero(np.abs(y) > 1e-3)
    return y[: min(len(y), nz[-1] + 1 + int(keep * SR))] if len(nz) else y


def bed_pools(species: set[str], cap: pd.DataFrame, per_species: int, rng: random.Random) -> dict:
    """species -> list of (quiet stretches, source row) from clean train-split recordings, + real SNRs."""
    out = {}
    for sp in species:
        cfg = SPECIES[sp]
        d = cap[(cap["species"] == sp) & (cap["split"] == "train") & (cap["p_human"] < 0.1) & (cap["p_traffic"] < 0.2)]
        d = d.drop_duplicates("obs_id").sample(frac=1, random_state=0)
        pool, snrs = [], []
        for _, r in d.iterrows():
            y, sr = sf.read(ROOT / "Dataset" / "processed" / "clips" / r["clip"])
            y = y if y.ndim == 1 else y.mean(1)
            snrs.append(peak_to_floor(y)[0])
            if len(pool) >= per_species:
                continue
            ev, _, _ = segment(y, sr, cfg["fmin"], cfg["fmax"], cfg["thr_db"], cfg["min_dur"], cfg["merge_gap"])
            qs = quiet_stretches(y, ev)
            if sum(len(q) for q in qs) >= 1.5 * SR:
                pool.append((qs, r))
        out[sp] = (pool, np.array(snrs))
        print(f"{sp}: {len(pool)} ambience source recordings, real peak-to-floor median {np.median(snrs):.1f} dB "
              f"(IQR {np.percentile(snrs, 25):.0f}-{np.percentile(snrs, 75):.0f}, n={len(snrs)})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="folder with SYNTHETIC wavs + manifest.csv")
    ap.add_argument("--audio-subdir", default="", help="wavs live in <gen>/<subdir> (e.g. audio_raw for a pack)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-species", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replace-species", nargs="*", default=["roe deer", "red deer"],
                    help="species whose generated background is measurably hissier than real (Code/eval/acoustics.py: "
                         "roe deer centroid 2.4 vs 1.1 kHz): gate out the hiss first, then real ambience at a real level. "
                         "Other species (wolf: 0.65 vs 0.78 kHz, level already real) keep their background, ambience under it")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    gen, out = Path(a.gen), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(gen / "manifest.csv")
    cap = pd.read_csv(ROOT / "Dataset" / "processed" / "tf_data" / "clips_captioned.csv", dtype={"obs_id": str})
    pools = bed_pools(set(man["species"]), cap, a.per_species, rng)
    # pass 1: prepare every clip (trim, optional de-hiss) and measure its own peak-to-floor
    prep = []
    for _, m in man.iterrows():
        src = gen / a.audio_subdir / m["file"]
        if not src.exists():
            continue
        y, sr = librosa.load(src, sr=SR, mono=True)
        y = trim_tail(y)
        if m["species"] in a.replace_species:
            y = denoise(y, SR)  # spectral gating (make_pack.denoise): generated hiss down ~13 dB, calls kept
        prep.append((m, y, peak_to_floor(y)))
    # rank-matched targets per species: draw as many real peak-to-floor values as there are clips and give the
    # cleanest clip the cleanest target. Clips can only get noisier, so this reproduces the real distribution
    # wherever the clip allows it (sampling at random would end up noisier than real: min of two distributions)
    targets = {}
    for sp in {m["species"] for m, _, _ in prep}:
        idx = [i for i, (m, _, _) in enumerate(prep) if m["species"] == sp]
        draw = sorted(rng.choice(list(pools[sp][1])) for _ in idx)
        for i, t in zip(sorted(idx, key=lambda i: prep[i][2][0]), draw):
            targets[i] = float(t)
    rows = []
    for i, (m, y, (snr0, pk, fl)) in enumerate(prep):
        pool, _ = pools[m["species"]]
        qs, r = rng.choice(pool)
        snr_t = targets[i]
        fl_t = pk - snr_t
        need = 10 * np.log10(max(10 ** (fl_t / 10) - 10 ** (fl / 10), 1e-12))
        lo = fl - 6  # never far below the clip's own floor: the real texture stays audible
        bed_db = max(need, lo)
        unit = bed_from(qs, len(y), rng)
        f = int(0.05 * SR)
        unit[:f] *= np.linspace(0, 1, f)
        unit[-f:] *= np.linspace(1, 0, f)
        for _ in range(4):  # calibrate: the measured peak-to-floor of the mix should land on the sampled real target
            mix = y + unit * 10 ** (bed_db / 20)
            err = peak_to_floor(mix)[0] - snr_t
            if abs(err) < 1 or (err < 0 and bed_db <= lo):
                break
            bed_db = max(lo, bed_db + err)
        mix = mix / (np.abs(mix).max() + 1e-9) * 10 ** (-1 / 20)
        name = m["file"].replace(".wav", "_amb.wav")
        sf.write(out / name, mix, SR, subtype="PCM_16")
        rows.append({**m.to_dict(), "file": name, "source_file": m["file"], "ambience": "replace" if m["species"] in a.replace_species else "under",
                     "gen_snr_db": round(snr0, 1), "target_snr_db": round(snr_t, 1),
                     "final_snr_db": round(peak_to_floor(mix)[0], 1), "bed_db_rel_floor": round(bed_db - fl, 1),
                     "amb_source_clip": r["clip"], "amb_obs_url": r["obs_url"], "amb_attribution": r["attribution"],
                     "amb_license": r["license"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "manifest.csv", index=False)
    for f in ("controllability.csv",):  # keep requested-vs-detected info next to the files if present
        if (gen / f).exists():
            shutil.copy2(gen / f, out / f"source_{f}")
    print(df.groupby("species")[["gen_snr_db", "target_snr_db", "final_snr_db", "bed_db_rel_floor"]].median().round(1))
    print(f"{len(df)} files -> {out}")


if __name__ == "__main__":
    main()
