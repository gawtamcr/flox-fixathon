#!/usr/bin/env python3
"""Assets for the "Tap the rhythm" composer (Compose tab of the jury page).

Grains: single AI-generated calls cut out of our generated clips (deer/wolf: final deer/wolf model; birds:
6-species model), from the clips the independent checker rates most species-like; their generated background
is gated out so the real ambience bed provides the background. Beds: real call-free ambience from training
recordings (compose_clips.bed_from), with the real per-species background level.

  python -I Code/static_space/make_grains.py      # -> Dataset/processed/compose_assets/
"""
from __future__ import annotations

import json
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
for sub in ("data", "gen"):
    sys.path.insert(0, str(ROOT / "Code" / sub))
from build_clips import SPECIES, segment  # noqa: E402
from compose_clips import bed_from, quiet_stretches  # noqa: E402
from make_pack import denoise  # noqa: E402

SR_MIX, SR_OUT = 44100, 22050
OUT = P / "compose_assets"
# species: (label, generated folders, call slug, call duration range s, bed source, real-level target dB)
SP = {
    "roe deer": ("Roe deer · alarm bark", [P / "pack_v1", P / "ctrl_v1e10s"], "alarm-bark", (0.15, 0.8), "mammal"),
    "grey wolf": ("Grey wolf · howl", [P / "pack_v1", P / "ctrl_v1e10s"], "howl", (0.8, 4.0), "mammal"),
    "canada goose": ("Canada goose · honk", [BR / "ctrl_birds6e3"], "honk", (0.08, 0.6), "bird"),
    "hooded crow": ("Hooded crow · caw", [BR / "ctrl_birds6e3"], "caw", (0.15, 0.9), "bird"),
}
N_GRAINS, N_BEDS = 14, 2


def p2f(y: np.ndarray, sr: int) -> float:
    n = int(0.05 * sr)
    fr = y[: len(y) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-10)
    return float(db.max() - np.percentile(db, 10))


def main() -> None:
    rng = random.Random(0)
    shutil.rmtree(OUT, ignore_errors=True)
    cap_m = pd.read_csv(P / "tf_data" / "clips_captioned.csv")
    cap_b = pd.read_csv(BR / "clips_captioned_birds.csv")
    manifest = {}
    for sp, (label, dirs, call, (dmin, dmax), src) in SP.items():
        cfg = SPECIES[sp]
        slug = sp.replace(" ", "-")
        (OUT / slug).mkdir(parents=True)
        cands = []
        for d in dirs:
            m = pd.read_csv(d / "manifest.csv").merge(pd.read_csv(d / "biolingual.csv")[["file", "target_p"]], on="file")
            m = m[(m["species"] == sp) & (m["call"] == call) & (m["target_p"] >= 0.5)]
            cands += [(float(r["target_p"]), d / r["file"]) for _, r in m.iterrows()]
        cands.sort(key=lambda t: -t[0])
        grains = []
        for _, f in cands:
            if len(grains) >= N_GRAINS:
                break
            y, _ = librosa.load(f, sr=SR_MIX, mono=True)
            ev, _, _ = segment(y, SR_MIX, cfg["fmin"], cfg["fmax"], cfg["thr_db"], cfg["min_dur"], cfg["merge_gap"])
            good = [e for e in ev if dmin <= e["dur"] <= dmax and e["level_db"] >= 15]
            if not good:
                continue
            e = max(good, key=lambda e: e["level_db"])  # the clearest call of this clip (one grain per clip: variety)
            a, b = max(0, int((e["start"] - 0.04) * SR_MIX)), min(len(y), int((e["end"] + 0.2) * SR_MIX))
            g = denoise(y[max(0, a - SR_MIX // 2): b + SR_MIX // 2], SR_MIX)[a - max(0, a - SR_MIX // 2):][: b - a]
            fi, fo = int(0.01 * SR_MIX), int(0.08 * SR_MIX)
            g[:fi] *= np.linspace(0, 1, fi)
            g[-fo:] *= np.linspace(1, 0, fo)
            g = librosa.resample(g, orig_sr=SR_MIX, target_sr=SR_OUT)
            g = g / (np.abs(g).max() + 1e-9) * 0.89
            name = f"SYNTHETIC_{slug}_grain{len(grains):02d}.wav"
            sf.write(OUT / slug / name, g, SR_OUT, subtype="PCM_16")
            grains.append({"file": f"{slug}/{name}", "dur": round(len(g) / SR_OUT, 3), "source": f.name})
        # ambience beds from real training recordings + the real background level of this species
        if src == "mammal":
            d = cap_m[(cap_m["species"] == sp) & (cap_m["split"] == "train")]
            root = P / "clips"
        else:
            d = cap_b[(cap_b["species"] == sp) & (cap_b["split"] == "train")]
            d = d[d["clip"].map(lambda c: (BR / "beds" / c).exists())]
            root = BR / "beds"
        d = d[(d["p_human"] < 0.1) & (d["p_traffic"] < 0.2)].drop_duplicates("obs_id").sample(frac=1, random_state=0)
        snrs, beds = [], []
        for _, r in d.iterrows():
            y, _ = librosa.load(root / r["clip"], sr=SR_MIX, mono=True)
            snrs.append(p2f(y, SR_MIX))
            if len(beds) >= N_BEDS:
                continue
            ev, _, _ = segment(y, SR_MIX, cfg["fmin"], cfg["fmax"], cfg["thr_db"], cfg["min_dur"], cfg["merge_gap"])
            qs = quiet_stretches(y, ev)
            if sum(len(q) for q in qs) < 2.0 * SR_MIX:
                continue
            bed = librosa.resample(bed_from(qs, 12 * SR_MIX, rng), orig_sr=SR_MIX, target_sr=SR_OUT)
            f = int(0.5 * SR_OUT)
            bed[:f] *= np.linspace(0, 1, f)
            bed[-f:] *= np.linspace(1, 0, f)
            bed = bed / (np.sqrt(np.mean(bed ** 2)) + 1e-9) * 0.1  # stored at RMS 0.1; level set in the browser
            name = f"REALAMBIENCE_{slug}_bed{len(beds)}.wav"
            sf.write(OUT / slug / name, np.clip(bed, -1, 1), SR_OUT, subtype="PCM_16")
            beds.append({"file": f"{slug}/{name}", "attribution": str(r["attribution"]), "license": str(r["license"]),
                         "url": str(r["obs_url"]).replace("http://", "https://")})
        manifest[slug] = {"label": label, "grains": grains, "beds": beds, "real_p2f_db": round(float(np.median(snrs)), 1),
                          "call_dur": round(float(np.median([g["dur"] for g in grains])), 2) if grains else 0}
        print(f"{sp}: {len(grains)} grains, {len(beds)} beds, real background level {np.median(snrs):.1f} dB "
              f"(n={len(snrs)}), median grain {manifest[slug]['call_dur']} s")
    json.dump(manifest, open(OUT / "compose.json", "w"), indent=1)
    print(f"total {sum(f.stat().st_size for f in OUT.rglob('*.wav')) / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
