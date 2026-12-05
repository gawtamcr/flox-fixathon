#!/usr/bin/env python3
"""Build (and optionally upload) the public sample gallery for the HF dataset Gawtam/fixathon.

Layout (HF AudioFolder: the Dataset Viewer shows an audio player per row):
  metadata.csv                 file_name, synthetic, set, model, species, call, prompt, seed, requested_*,
                               biolingual_top1, biolingual_species_score, detected_calls, license, attribution, source_url
  synthetic/<set>/SYNTHETIC_*.wav
  real/<species>/<clip>.wav    held-out iNaturalist clips (CC0 / CC-BY / CC-BY-NC only: no ND, no SA)
  README.md                    dataset card (synthetic notice, licenses, credits)

  python -I Code/review/make_hf_dataset.py                  # build Dataset/processed/hf_dataset
  python -I Code/review/make_hf_dataset.py --upload         # + upload (needs HF_TOKEN in .env)
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "Dataset" / "processed"
REPO = "Gawtam/fixathon"
SETS = {"pack_v0s": "zero-shot TangoFlux", "ctrl_v0s": "zero-shot TangoFlux", "ctrl_v1e10s": "fine-tuned TangoFlux (epoch 10)",
        "pack_v1": "fine-tuned TangoFlux (final = epoch 10)", "ctrl_final": "fine-tuned TangoFlux (final)",
        "pack_v1_amb": "fine-tuned TangoFlux + REAL field ambience (calls synthetic, background real, credited)",
        "birds_results/ctrl_birds_zs": "zero-shot TangoFlux (birds)",
        "birds_results/ctrl_birds6e3": "fine-tuned 6-species TangoFlux, epoch 3 (deer, wolf, goose, jackdaw, crow)"}
FIGS = ["ctrl_v0s.png", "ctrl_v1e10s.png", "acoustics_real_vs_gen.png", "ctrl_birds_zs.png", "ctrl_birds6e3.png", "listening_test_v2.png"]
FIG_URL = "https://huggingface.co/datasets/Gawtam/fixathon/resolve/main/figures/"
REAL_LICENSES = {"cc0", "cc-by", "cc-by-nc"}

CARD = """---
license: cc-by-nc-4.0
task_categories:
- text-to-audio
tags:
- bioacoustics
- synthetic
- animal-sounds
- wildlife
pretty_name: "What did the fox say? Controllable synthetic wolf & deer calls"
---

# What did the fox say? Controllable synthetic wolf & deer calls

> ⚠️ **Rows with `synthetic = true` are AI-generated audio, not recordings of animals.** Do not use them as real
> observations or mix them into bioacoustic training/evaluation data as real. Every synthetic file name starts with `SYNTHETIC_`.

Hackathon prototype (Norrsken Fixathon Stockholm 2026, Physical AI · Flox track C): prompt-controllable animal-call
generation for wildlife deterrence. Idea: animals habituate to repeated predator/alarm playback, so generate
**non-repeating variants** of the same call, steerable by prompt (species, call type, number of calls, interval, distance).

## Contents
| column | meaning |
|---|---|
| `synthetic` | true = generated, false = real held-out recording |
| `set` | `pack_v0` / `ctrl_v0` zero-shot TangoFlux · `pack_v1` / `ctrl_v1` TangoFlux fine-tuned on wolf + deer field recordings · `real` |
| `prompt` | text prompt (natural language for zero-shot, score tags like `roe deer \\| alarm bark \\| count: 3 \\| interval: 2.0 s \\| distance: near` for fine-tuned) |
| `requested_count`, `requested_interval_s`, `requested_distance` | what the prompt asked for (control grid) |
| `biolingual_top1`, `biolingual_species_score` | independent zero-shot check with [BioLingual](https://huggingface.co/davidrrobinson/BioLingual): what animal does it hear, and probability of the requested species |
| `detected_calls` | calls detected in the audio by our energy detector (for count adherence) |
| `license`, `attribution`, `source_url` | for real recordings (iNaturalist) |

## Results (Sat 5 Dec, 12:00)
Same 24-prompt control grid × 4 seeds (96 distinct clips per model; roe deer: requested 1–5 barks; wolf: 1–3 howls).

| | zero-shot TangoFlux (v0) | fine-tuned, epoch 10 (v1, final) |
|---|---|---|
| roe-deer prompts heard as **roe deer** by BioLingual | **0 %** (heard as dog bark) | **56 %** |
| roe-deer bark count: exact / within ±1 | 26 % / 58 % | 35 % / 76 % |
| wolf prompts heard as wolf | 88 % | 100 % |
| validation loss on real-audio frames (fixed seeds) | 1.338 | **1.012** (−24 %) |

**Real field ambience** (set `pack_v1_amb`): the generated calls laid into call-free stretches of real training
recordings, at the background level real recordings have (per-file ambience credit in `attribution`). Background
level / spectral centroid: roe deer real 25 dB / 1.1 kHz, fine-tuned 24 dB / 2.4 kHz, **with ambience 23 dB / 1.2 kHz**;
wolf real 14 dB / 0.8 kHz, with ambience 15 dB / 0.7 kHz. The calls stay synthetic.

**Birds (scalability test):** sets `ctrl_birds_zs` (zero-shot) and `ctrl_birds6e3` (one model fine-tuned on deer, wolf,
Canada goose, jackdaw, hooded crow; 50 min from download to trained model). Heard as the species, zero-shot → 6-species:
goose 19 → 56 %, crow 44 → 84 %, jackdaw 0 → 0 % (not learned). The same model is heard as roe deer in 89 % of clips
(deer/wolf model: 56 %) with equal bark counting; training longer (epoch 6) broke roe-deer counting. Details: GitHub `Files/experiments.md`.

Tempo: numeric intervals are ignored; tempo words ("slow" vs "fast") give 2.05 s vs 1.67 s between barks in a separate
run. Caveats: counts come from an energy-based call detector (unreliable for long howls and flocks); species are judged
by one zero-shot model; red-deer prompts are often heard as roe deer.

**Listening test:** 7 named pairs (deer, wolf, birds), background level matched inside each pair: listeners picked the real
recording in 48 % of 54 pairs (11 listeners, 95 % CI 35–61 %), i.e. chance; off-the-shelf clips without matching: 10/10 spotted.

![count adherence, zero-shot]({fig}ctrl_v0s.png)
![count adherence, fine-tuned epoch 10]({fig}ctrl_v1e10s.png)
![background noise, generated vs real]({fig}acoustics_real_vs_gen.png)
![listening test]({fig}listening_test_v2.png)

## How it was made
- Generator: [TangoFlux](https://huggingface.co/declare-lab/TangoFlux) (declare-lab), **non-commercial research license**
  (Stability AI Community License; "Powered by Stability AI"). Fine-tuned (v1) on ~100 min of open-licensed iNaturalist
  recordings of grey wolf, roe deer and red deer with automatically derived score-tag captions (cf. BeVo, arXiv 2610.16382).
- Real clips: held out from training; CC0 / CC-BY / CC-BY-NC only, credited per row.

## Licenses & credits
Synthetic audio: CC BY-NC 4.0, subject to the TangoFlux model license. Real recordings: per-row license (credit the
recordist as given in `attribution`). Recordings from [iNaturalist](https://www.inaturalist.org) contributors.
"""


def trim_copy(src: Path, dst: Path) -> None:
    y, sr = sf.read(src)
    nz = np.flatnonzero(np.abs(y) > 1e-3)
    if len(nz):
        y = y[: min(len(y), nz[-1] + int(0.3 * sr))]
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, y, sr, subtype="PCM_16")


def build(out: Path, n_real_per_call: int) -> pd.DataFrame:
    shutil.rmtree(out, ignore_errors=True)
    rows = []
    for name, model in SETS.items():
        d = P / name
        name = Path(name).name  # set label / folder in the dataset
        if not (d / "manifest.csv").exists():
            continue
        m = pd.read_csv(d / "manifest.csv")
        if (d / "biolingual.csv").exists():
            m = m.merge(pd.read_csv(d / "biolingual.csv")[["file", "top1", "target_p"]], on="file", how="left")
        if (d / "controllability.csv").exists():
            m = m.merge(pd.read_csv(d / "controllability.csv")[["file", "det_count"]], on="file", how="left")
        for _, r in m.iterrows():
            assert str(r["file"]).startswith("SYNTHETIC_")
            fn = f"synthetic/{name}/{r['file']}"
            trim_copy(d / r["file"], out / fn)
            rows.append({"file_name": fn, "synthetic": True, "set": name, "model": model, "species": r["species"],
                         "call": r["call"], "prompt": r["prompt"], "seed": r["seed"],
                         "requested_count": r.get("count", ""), "requested_interval_s": r.get("interval", ""),
                         "requested_distance": r.get("distance", ""), "biolingual_top1": r.get("top1", ""),
                         "biolingual_species_score": round(float(r["target_p"]), 3) if pd.notna(r.get("target_p")) else "",
                         "detected_calls": int(r["det_count"]) if pd.notna(r.get("det_count")) else "",
                         "license": "CC-BY-NC-4.0 (TangoFlux non-commercial)" + (f"; ambience {r['amb_license']}" if "amb_license" in r else ""),
                         "attribution": "AI-generated" + (f"; ambience: {r['amb_attribution']}" if "amb_attribution" in r else ""),
                         "source_url": r.get("amb_obs_url", "")})
    cap = pd.read_csv(P / "tf_data" / "clips_captioned.csv")
    real = cap[cap["split"].isin(["val", "test"]) & cap["license"].isin(REAL_LICENSES)]
    for (sp, call), g in real.groupby(["species", "call"]):
        for _, r in g.head(n_real_per_call).iterrows():
            fn = f"real/{r['clip']}"
            trim_copy(P / "clips" / r["clip"], out / fn)
            rows.append({"file_name": fn, "synthetic": False, "set": "real", "model": "", "species": sp, "call": call,
                         "prompt": r["caption"], "seed": "", "requested_count": "", "requested_interval_s": "",
                         "requested_distance": "", "biolingual_top1": r.get("top1", ""),
                         "biolingual_species_score": round(float(r["target_p"]), 3), "detected_calls": int(r["count"]),
                         "license": r["license"], "attribution": r["attribution"], "source_url": r["obs_url"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "metadata.csv", index=False)
    (out / "README.md").write_text(CARD.replace("{fig}", FIG_URL))
    (out / "figures").mkdir(exist_ok=True)
    for f in FIGS:
        if (ROOT / "Files" / "figures" / f).exists():
            shutil.copy2(ROOT / "Files" / "figures" / f, out / "figures" / f)
    print(df.groupby(["set", "species"]).size().to_string())
    print(f"{len(df)} rows, {sum(f.stat().st_size for f in out.rglob('*.wav')) / 1e6:.0f} MB → {out}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P / "hf_dataset"))
    ap.add_argument("--real-per-call", type=int, default=4)
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    build(out, a.real_per_call)
    if a.upload:
        from huggingface_hub import HfApi

        tok = os.environ.get("HF_TOKEN")
        if not tok and (ROOT / ".env").exists():
            for line in (ROOT / ".env").read_text().splitlines():
                if line.startswith("HF_TOKEN="):
                    tok = line.split("=", 1)[1].strip().strip("'\"")
        assert tok, "HF_TOKEN missing (.env)"
        api = HfApi(token=tok)
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(out), delete_patterns=["*.wav", "metadata.csv"],
                          commit_message="Update sample gallery")
        print(f"uploaded → https://huggingface.co/datasets/{REPO}")


if __name__ == "__main__":
    main()
