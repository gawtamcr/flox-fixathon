#!/usr/bin/env python3
"""Assemble the HF Space folder: matched real/synthetic stimuli, gallery and attribution.

Real clips come from the held-out val/test splits only (never used for training) and carry
their iNat attribution. Synthetic clips are picked among those the independent BioLingual model
recognises as the right species. Both sides of a pair get the SAME length, sample rate
(22.05 kHz: removes the "generated audio has more treble than compressed field recordings" tell),
fades and peak level, so listeners judge the sound itself.

  python -I Code/study/make_study.py --gen v0=out/pack_v0 --gen v1=out/pack_v1 --out Dataset/processed/space
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
SR = 22050
CALLS = {("roe deer", "alarm bark"): "alarm-bark", ("grey wolf", "howl"): "howl", ("red deer", "alarm bark"): "alarm-bark"}


def active_len(src: Path) -> float:
    """Seconds until the last non-silent sample (generated clips end in digital silence)."""
    y, sr = sf.read(src)
    y = y if y.ndim == 1 else y.mean(axis=1)
    nz = np.flatnonzero(np.abs(y) > 1e-3)
    return (nz[-1] + 1) / sr if len(nz) else len(y) / sr


def prep(src: Path, dst: Path, length: float, start: float = 0.0) -> None:
    y, _ = librosa.load(src, sr=SR, mono=True, offset=start, duration=length)
    n = int(length * SR)
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    f = int(0.03 * SR)
    y[:f] *= np.linspace(0, 1, f)
    y[-f:] *= np.linspace(1, 0, f)
    y = y / (np.abs(y).max() + 1e-9) * 10 ** (-1 / 20)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, y, SR, subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="append", required=True, help="tag=folder (manifest.csv + biolingual.csv)")
    ap.add_argument("--captions", default=str(ROOT / "Dataset/processed/tf_data/clips_captioned.csv"))
    ap.add_argument("--clips", default=str(ROOT / "Dataset/processed/clips"))
    ap.add_argument("--out", default=str(ROOT / "Dataset/processed/space"))
    ap.add_argument("--pairs-per-cell", type=int, default=5, help="pairs per (species/call, model)")
    ap.add_argument("--singles-per-cell", type=int, default=2)
    ap.add_argument("--len", type=float, default=6.0)
    a = ap.parse_args()
    rng = random.Random(0)
    out = Path(a.out)
    for sub in ("stimuli", "gallery"):
        shutil.rmtree(out / sub, ignore_errors=True)
    import sys
    sys.path.insert(0, str(ROOT / "Code" / "eval"))
    from biolingual import TARGETS

    cap = pd.read_csv(a.captions, dtype={"obs_id": str})
    ok = cap.apply(lambda r: r["top1_animal"] in TARGETS[r["species"]], axis=1)
    real = cap[cap["split"].isin(["val", "test"]) & ok]
    gens = {}
    for spec in a.gen:
        tag, folder = spec.split("=", 1)
        m = pd.read_csv(Path(folder) / "manifest.csv").merge(pd.read_csv(Path(folder) / "biolingual.csv")[["file", "target_p", "target_top1_animal"]], on="file")
        m["dir"] = folder
        gens[tag] = m
    stim, att, used_real, used_gen = [], [], set(), set()
    for (sp, call), gcall in CALLS.items():
        rpool = real[(real["species"] == sp) & (real["call"] == call)].sample(frac=1, random_state=0)
        rlist = [r for _, r in rpool.iterrows()]
        for tag, m in gens.items():
            # best-scoring seed per prompt first (zero-shot deer clips stay in, so v0 vs v1 is a fair comparison)
            gpool = m[(m["species"] == sp) & (m["call"] == gcall)].sort_values("target_p", ascending=False)
            # a derived condition (e.g. v1amb = v1 + real ambience) never reuses a generated clip another condition used
            base = gpool["source_file"] if "source_file" in gpool else gpool["file"]
            gpool = gpool[~base.isin(used_gen)]
            need = a.pairs_per_cell + a.singles_per_cell
            first = gpool.drop_duplicates("id")
            gpool = pd.concat([first, gpool.drop(first.index)]).head(need)
            for k, (_, g) in enumerate(gpool.iterrows()):
                if not rlist:
                    break
                r = rlist.pop(0)
                used_real.add(r["clip"])
                used_gen.add(g.get("source_file", g["file"]) if "source_file" in g else g["file"])
                L = min(a.len, float(r["dur_s"]), active_len(Path(g["dir"]) / g["file"]))
                item = f"{sp.replace(' ', '')}_{tag}_{k}"
                rf, gf = f"real/{item}.wav", f"synthetic/SYNTHETIC_{item}.wav"
                prep(Path(a.clips) / r["clip"], out / "stimuli" / rf, L)
                prep(Path(g["dir"]) / g["file"], out / "stimuli" / gf, L)
                att.append(r)
                if k < a.pairs_per_cell:
                    stim.append({"kind": "pair", "item_id": item, "species": sp, "call": call, "real": rf, "synthetic": gf, "model": tag})
                else:  # singles: alternate real / synthetic
                    keep_real = k % 2 == 0
                    stim.append({"kind": "single", "item_id": item, "species": sp, "call": call,
                                 "real": rf if keep_real else "", "synthetic": "" if keep_real else gf, "model": tag})
    pd.DataFrame(stim).to_csv(out / "stimuli" / "stimuli.csv", index=False)
    # gallery: 3 seeds of a few prompts per model, original quality
    gal = []
    for tag, m in gens.items():
        for pid, grp in m.groupby("id"):
            for _, g in grp.head(3).iterrows():
                dst = out / "gallery" / g["file"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                y, sr = sf.read(Path(g["dir"]) / g["file"])
                y = y[: int(active_len(Path(g["dir"]) / g["file"]) * sr) + int(0.3 * sr)]
                sf.write(dst, y, sr, subtype="PCM_16")
                gal.append({"section": f"{g['species']} · model {tag}", "prompt": g["prompt"], "file": g["file"], "model": tag})
    for fig in sorted((ROOT / "Files" / "figures").glob("ctrl_*.png")) + sorted((ROOT / "Files" / "figures").glob("acoustics_*.png")):
        shutil.copy2(fig, out / "gallery" / fig.name)
        gal.append({"section": "Controllability", "prompt": fig.stem, "file": fig.name, "model": ""})
    pd.DataFrame(gal).to_csv(out / "gallery" / "gallery.csv", index=False)
    lines = ["# About", "", "Real recordings used in the listening test (held out from training), from iNaturalist:", ""]
    for r in att:
        lines.append(f"- {r['species']}: {r['attribution']} ({r['license']}) — {r['obs_url']}")
    lines += ["", "Synthetic clips: generated with TangoFlux (declare-lab, non-commercial research license; "
              "Powered by Stability AI), fine-tuned on the iNaturalist recordings above and others (CC0/CC-BY/CC-BY-NC/-SA).",
              "Synthetic audio is never presented as a real observation."]
    (out / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n")
    shutil.copy2(ROOT / "Code" / "study" / "app.py", out / "app.py")
    shutil.copy2(ROOT / "Code" / "study" / "requirements.txt", out / "requirements.txt")
    shutil.copy2(ROOT / "Code" / "study" / "README.md", out / "README.md")
    print(pd.DataFrame(stim).groupby(["kind", "species", "model"]).size().to_string())
    print(f"space folder → {out}")


if __name__ == "__main__":
    main()
