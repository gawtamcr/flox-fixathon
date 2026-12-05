#!/usr/bin/env python3
"""Assemble a delivery pack for Flox field tests from a generated folder.

Picks the best seeds per prompt by the independent BioLingual species score (optionally
restricted to an allow-list of files a human listened to and approved), copies them with a
README (synthetic-audio notice, prompts, model, license, suggested trial protocol), and zips it.

  python -I Code/gen/make_pack.py --gen Dataset/processed/pack_v0 --name flox_pack_v0 --per-prompt 2
  python -I Code/gen/make_pack.py --gen ... --approved approved.txt   # one filename per line
"""
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

README = """SYNTHETIC ANIMAL SOUNDS: {name}
=====================================
Generated {date} by the "What did the fox say?" team (Norrsken Fixathon 2026, Flox track).

EVERY FILE IN THIS FOLDER IS AI-GENERATED (SYNTHETIC). None is a recording of a real animal.
Do not present them as real observations or add them to bioacoustic datasets as real data.

Model: {model}
  - "v0" = TangoFlux text-to-audio, zero-shot (no fine-tuning)
  - "v1" = TangoFlux fine-tuned on ~100 min of wolf / roe deer / red deer field recordings (iNaturalist, CC licenses)
  - "v1e10" = the same fine-tune, early checkpoint after 10 of 40 epochs (early delivery)
Prompts for v1 are score tags (species | call | count | interval | distance), the format the model was trained on.
Known limits: the call COUNT follows the prompt roughly (often one fewer); the INTERVAL and DISTANCE tags are not
reliably followed yet.
Format: WAV, 44.1 kHz, 16-bit, mono, peak-normalised to -1 dBFS.
License: TangoFlux weights are for NON-COMMERCIAL RESEARCH use (Stability AI Community License / WavCaps terms);
training audio is mostly CC-BY-NC. Treat client trials as a research pilot.

Why many variants of the same prompt: animals habituate to a repeated deterrent sound. Each file is a new
variant of the same call type, so playback never has to repeat exactly.

Suggested field-trial protocol (to measure habituation, not just first reaction):
  - Conditions: (a) one fixed real recording repeated, (b) rotating generated variants, (c) control noise.
  - Same speaker, level and site; randomise condition order per night.
  - Log per event: species, distance, response (none / alert / flee), latency, time to return.
  - Compare how fast the response fades over repeated exposures in (a) vs (b).

Files (file · prompt · independent species score from BioLingual, 0-1):
{table}
"""


def denoise(y, sr, strength: float = 1.5, floor_db: float = -15.0):
    """Mild spectral gating: noise profile from the quietest 25% of frames, soft mask with a -15 dB floor
    (keeps some background so it doesn't sound 'underwater')."""
    import librosa
    import numpy as np
    from scipy.ndimage import uniform_filter

    S = librosa.stft(y, n_fft=2048, hop_length=512)
    mag, ph = np.abs(S), np.angle(S)
    e = mag.sum(axis=0)
    quiet = e <= np.percentile(e, 25)
    noise = (np.median(mag[:, quiet], axis=1, keepdims=True) if quiet.sum() > 3
             else np.percentile(mag, 20, axis=1, keepdims=True))
    gain = np.clip(1 - strength * noise / (mag + 1e-9), 10 ** (floor_db / 20), 1.0)
    gain = uniform_filter(gain, size=(3, 5))
    out = librosa.istft(gain * mag * np.exp(1j * ph), hop_length=512, length=len(y))
    return out / (np.abs(out).max() + 1e-9) * 10 ** (-1 / 20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="folder with SYNTHETIC wavs, manifest.csv, biolingual.csv")
    ap.add_argument("--name", required=True)
    ap.add_argument("--per-prompt", type=int, default=2)
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--approved", default=None, help="optional text file with approved filenames")
    ap.add_argument("--out", default=str(ROOT / "Dataset" / "processed" / "deliveries"))
    ap.add_argument("--prefer-count-match", action="store_true",
                    help="rank seeds whose detected call count equals the requested count first (needs controllability.csv)")
    ap.add_argument("--denoise", action="store_true", help="audio/ = mildly denoised for playback, audio_raw/ = as generated")
    a = ap.parse_args()
    gen = Path(a.gen)
    m = pd.read_csv(gen / "manifest.csv").merge(pd.read_csv(gen / "biolingual.csv")[["file", "target_p", "top1"]], on="file")
    m["count_match"] = True
    if a.prefer_count_match and (gen / "controllability.csv").exists():
        c = pd.read_csv(gen / "controllability.csv")[["file", "det_count"]]
        m = m.merge(c, on="file", how="left")
        m["count_match"] = m["count"].isna() | (m["det_count"] == m["count"])
    if a.approved:
        ok = {l.strip() for l in open(a.approved) if l.strip()}
        m = m[m["file"].isin(ok)]
    m = m[m["target_p"] >= a.min_score]
    pick = (m.sort_values(["count_match", "target_p"], ascending=False).groupby("id").head(a.per_prompt)
            .sort_values(["species", "id", "seed"]))
    out = Path(a.out) / a.name
    shutil.rmtree(out, ignore_errors=True)
    (out / "audio").mkdir(parents=True)
    import numpy as np
    import soundfile as sf

    for f in pick["file"]:
        assert f.startswith("SYNTHETIC_")
        y, sr = sf.read(gen / f)
        nz = np.flatnonzero(np.abs(y) > 1e-3)  # trim digital silence the model pads after the sound ends
        y = y[: min(len(y), (nz[-1] + int(0.3 * sr)) if len(nz) else len(y))]
        if a.denoise:
            (out / "audio_raw").mkdir(exist_ok=True)
            sf.write(out / "audio_raw" / f, y, sr, subtype="PCM_16")
            y = denoise(y, sr)
        sf.write(out / "audio" / f, y, sr, subtype="PCM_16")
    table = "\n".join(f"  {r.file} · {r.prompt} · {r.target_p:.2f}"
                      + ("" if pd.isna(r.count) else f" · requested {int(r.count)} calls, detected {int(r.det_count) if 'det_count' in pick and pd.notna(r.det_count) else '?'}")
                      for r in pick.itertuples())
    if a.denoise:
        table = ("audio/ = mildly denoised for speaker playback (spectral gating, residual noise kept at -15 dB);\n"
                 "audio_raw/ = exactly as generated (includes the field-recording background the model learned).\n\n" + table)
    (out / "README.txt").write_text(README.format(name=a.name, date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                                                  model=", ".join(sorted(pick["tag"].astype(str).unique())), table=table))
    pick.to_csv(out / "manifest.csv", index=False)
    z = shutil.make_archive(str(out), "zip", out)
    print(f"{len(pick)} files from {pick['id'].nunique()} prompts → {out}  (zip: {z})")
    print(pick.groupby("species").size().to_string())


if __name__ == "__main__":
    main()
