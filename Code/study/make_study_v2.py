#!/usr/bin/env python3
"""Listening test v2: 7 named pairs (real vs AI) with the SAME background level inside each pair.

Slots: roe deer x2, red deer, grey wolf, Canada goose, jackdaw, hooded crow; each slot draws from a pool
(roe deer 6 pairs, others 3), so results are not tied to single clips.
  real   held-out val/test recordings (never trained on), recognised as the species by BioLingual, open licences
  AI     deer + wolf: final deer/wolf model (pack_v1); birds: 6-species model epoch 3 (ctrl_birds6e3);
         per species the clips BioLingual rates most species-like, one per prompt
Fair background: the AI clip's own background is gated out (make_pack.denoise) and replaced by real ambience
from a DIFFERENT training recording of the same species, calibrated so its peak-to-floor level equals that of
its real partner (measured on the final 22.05 kHz files). Both clips: same length, fades, peak level.

  python -I Code/study/make_study_v2.py --out Dataset/processed/space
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
P = ROOT / "Dataset" / "processed"
BR = P / "birds_results"
for sub in ("data", "gen", "eval"):
    sys.path.insert(0, str(ROOT / "Code" / sub))
from build_clips import SPECIES, segment  # noqa: E402
from compose_clips import bed_from, quiet_stretches  # noqa: E402
from make_pack import denoise  # noqa: E402
from biolingual import TARGETS  # noqa: E402

SR_MIX, SR = 44100, 22050
SLOTS = ["roe deer", "roe deer", "red deer", "grey wolf", "canada goose", "jackdaw", "hooded crow"]
POOL = {"roe deer": 6}
CFG = {  # species: real call type, AI folder, AI call slug, real source
    "roe deer": ("alarm bark", P / "pack_v1", "alarm-bark", "mammal"),
    "red deer": ("alarm bark", P / "pack_v1", "alarm-bark", "mammal"),
    "grey wolf": ("howl", P / "pack_v1", "howl", "mammal"),
    "canada goose": ("honk", BR / "ctrl_birds6e3", "honk", "bird"),
    "jackdaw": ("chak call", BR / "ctrl_birds6e3", "chak-call", "bird"),
    "hooded crow": ("caw", BR / "ctrl_birds6e3", "caw", "bird"),
}
OK_LIC = {"cc0", "cc-by", "cc-by-nc"}


def p2f(y: np.ndarray, sr: int) -> float:
    """peak-to-floor (dB): loudest 50 ms frame minus 10th-percentile frame."""
    n = int(0.05 * sr)
    fr = y[: len(y) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-10)
    return float(db.max() - np.percentile(db, 10))


def finish(y44: np.ndarray, length: float) -> np.ndarray:
    """-> 22.05 kHz, exact length, 30 ms fades, peak -1 dBFS (same treatment for real and AI)."""
    y = librosa.resample(y44, orig_sr=SR_MIX, target_sr=SR)
    n = int(length * SR)
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    f = int(0.03 * SR)
    y[:f] *= np.linspace(0, 1, f)
    y[-f:] *= np.linspace(1, 0, f)
    return y / (np.abs(y).max() + 1e-9) * 10 ** (-1 / 20)


def active_len(y: np.ndarray, sr: int) -> float:
    nz = np.flatnonzero(np.abs(y) > 1e-3)
    return (nz[-1] + 1) / sr if len(nz) else len(y) / sr


def bed_pool(sp: str, cap_m: pd.DataFrame, cap_b: pd.DataFrame) -> list:
    cfg = SPECIES[sp]
    if CFG[sp][3] == "mammal":
        d = cap_m[(cap_m["species"] == sp) & (cap_m["split"] == "train")]
        root = P / "clips"
    else:
        d = cap_b[(cap_b["species"] == sp) & (cap_b["split"] == "train")]
        d = d[d["clip"].map(lambda c: (BR / "beds" / c).exists())]
        root = BR / "beds"
    d = d[(d["p_human"] < 0.1) & (d["p_traffic"] < 0.2)].drop_duplicates("obs_id")
    pool = []
    for _, r in d.iterrows():
        y, sr = librosa.load(root / r["clip"], sr=SR_MIX, mono=True)
        ev, _, _ = segment(y, sr, cfg["fmin"], cfg["fmax"], cfg["thr_db"], cfg["min_dur"], cfg["merge_gap"])
        qs = quiet_stretches(y, ev)
        if sum(len(q) for q in qs) >= 1.5 * SR_MIX:
            pool.append((qs, r))
        if len(pool) >= 40:
            break
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P / "space"))
    ap.add_argument("--max-len", type=float, default=6.0)
    a = ap.parse_args()
    rng = random.Random(0)
    out = Path(a.out)
    shutil.rmtree(out / "stimuli", ignore_errors=True)
    (out / "stimuli" / "real").mkdir(parents=True)
    (out / "stimuli" / "synthetic").mkdir(parents=True)
    cap_m = pd.read_csv(P / "tf_data" / "clips_captioned.csv", dtype={"obs_id": str})
    cap_b = pd.read_csv(BR / "clips_captioned_birds.csv", dtype={"obs_id": str})
    stim, credits = [], []
    for sp, (call, gdir, gcall, src) in CFG.items():
        need = POOL.get(sp, 3)
        cap, croot = (cap_m, P / "clips") if src == "mammal" else (cap_b, BR / "real")
        real = cap[(cap["species"] == sp) & (cap["call"] == call) & cap["split"].isin(["val", "test"])
                   & cap["license"].isin(OK_LIC) & cap["top1_animal"].isin(TARGETS[sp])]
        real = real[real["clip"].map(lambda c: (croot / c).exists())].sort_values("target_p", ascending=False)
        m = pd.read_csv(gdir / "manifest.csv").merge(pd.read_csv(gdir / "biolingual.csv")[["file", "target_p"]], on="file")
        gen = m[(m["species"] == sp) & (m["call"] == gcall)].sort_values("target_p", ascending=False)
        gen = gen.drop_duplicates("id")  # one clip per prompt: variety
        beds = bed_pool(sp, cap_m, cap_b)
        print(f"{sp}: {len(real)} real candidates, {len(gen)} AI candidates (1 per prompt), {len(beds)} ambience recordings")
        used_gen, k = set(), 0
        for _, r in real.iterrows():
            if k >= need:
                break
            yr, _ = librosa.load(croot / r["clip"], sr=SR_MIX, mono=True)
            for _, g in gen.iterrows():
                if g["file"] in used_gen:
                    continue
                yg, _ = librosa.load(gdir / g["file"], sr=SR_MIX, mono=True)
                L = min(a.max_len, len(yr) / SR_MIX, active_len(yg, SR_MIX))
                if L < 2.5:
                    continue
                rf = finish(yr[: int(L * SR_MIX)], L)
                snr_r = p2f(rf, SR)
                yg = denoise(yg[: int(L * SR_MIX) + SR_MIX // 10], SR_MIX)[: int(L * SR_MIX)]
                if p2f(finish(yg, L), SR) < snr_r - 1:  # AI clip already noisier than its partner: try the next one
                    continue
                qs, br = rng.choice(beds)
                unit = bed_from(qs, len(yg), rng)
                fl = 20 * np.log10(np.sqrt(np.mean(yg ** 2)) + 1e-10) - 20  # starting guess, refined below
                for _ in range(12):  # calibrate on the FINAL file: AI peak-to-floor = real partner's
                    gf = finish(yg + unit * 10 ** (fl / 20), L)
                    err = p2f(gf, SR) - snr_r
                    if abs(err) < 0.75:
                        break
                    fl += float(np.clip(err, -12, 12))
                if abs(p2f(gf, SR) - snr_r) > 1.5:  # calibration failed (e.g. near-silent AI clip): try the next one
                    continue
                item = f"v2_{sp.replace(' ', '')}_{k}"
                rpath, gpath = f"real/{item}.wav", f"synthetic/SYNTHETIC_{item}.wav"
                sf.write(out / "stimuli" / rpath, rf, SR, subtype="PCM_16")
                sf.write(out / "stimuli" / gpath, gf, SR, subtype="PCM_16")
                stim.append({"kind": "pair", "item_id": item, "species": sp, "call": call, "real": rpath, "synthetic": gpath,
                             "model": "ours+matched_ambience", "len_s": round(L, 2), "real_p2f_db": round(snr_r, 1),
                             "ai_p2f_db": round(p2f(gf, SR), 1), "real_clip": r["clip"], "ai_source": g["file"],
                             "ai_prompt": g["prompt"], "ai_checker_p": round(float(g["target_p"]), 2), "bed_clip": br["clip"]})
                credits.append((sp, "real", r["attribution"], r["license"], r["obs_url"]))
                credits.append((sp, "ambience under AI clip", br["attribution"], br["license"], br["obs_url"]))
                used_gen.add(g["file"])
                k += 1
                break
        if k < need:
            print(f"  WARNING {sp}: only {k}/{need} pairs")
    df = pd.DataFrame(stim)
    df.to_csv(out / "stimuli" / "stimuli.csv", index=False)
    print(df[["item_id", "len_s", "real_p2f_db", "ai_p2f_db", "ai_checker_p"]].to_string(index=False))
    print(f"max |real - AI| background level difference: {(df['real_p2f_db'] - df['ai_p2f_db']).abs().max():.1f} dB")
    lines = ["# About", "", "Listening test v2: 7 pairs, each one real field recording and one AI-generated (SYNTHETIC) clip of "
             "the same animal. Inside each pair the background level is matched: the AI clip sits in real ambience from a "
             "different recording, calibrated to its real partner's level.", "", "Recordings used (iNaturalist):", ""]
    for sp, role, who, lic, url in sorted(set(credits)):
        lines.append(f"- {sp} ({role}): {who}, {lic.upper()}, {url}")
    (out / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
