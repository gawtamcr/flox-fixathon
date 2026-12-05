#!/usr/bin/env python3
"""BioLingual (animal-sound CLAP) zero-shot species scores + audio embeddings.

An *independent* model (not our generator) checks "does this sound like a wolf / roe deer?".
Used to (1) filter contaminated training clips, (2) score generated clips, (3) give
embeddings for diversity / nearest-neighbour / FAD-style metrics.

Usage:
  python -I Code/eval/biolingual.py --dir out/pack_v0 --out out/pack_v0/biolingual.csv --emb out/pack_v0/emb.npz
  python -I Code/eval/biolingual.py --dir Dataset/processed/clips/roe_deer --species "roe deer" --out ...
"""
from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch

MODEL_ID = "davidrrobinson/BioLingual"
SR = 48000

LABELS = {
    "wolf_howl": "Sound of a grey wolf howling",
    "wolf_growl": "Sound of a wolf growling",
    "dog_bark": "Sound of a dog barking",
    "roe_deer": "Sound of a roe deer barking",
    "red_deer_bark": "Sound of a red deer barking",
    "red_deer_roar": "Sound of a red deer stag roaring",
    "birdsong": "Sound of birds singing",
    "human": "Sound of a human voice",
    "wind": "Sound of wind noise",
    "rain": "Sound of rain",
    "traffic": "Sound of road traffic",
    "insects": "Sound of insects buzzing",
}
TARGETS = {
    "grey wolf": {"wolf_howl", "wolf_growl"},
    "roe deer": {"roe_deer"},
    "red deer": {"red_deer_bark", "red_deer_roar"},
}
ANIMAL_KEYS = ["wolf_howl", "wolf_growl", "dog_bark", "roe_deer", "red_deer_bark", "red_deer_roar"]
# bird scalability test: used only with --labelset all, so mammal scores stay comparable with earlier runs
BIRD_LABELS = {
    "canada_goose": "Sound of a Canada goose honking",
    "jackdaw": "Sound of a jackdaw calling",
    "hooded_crow": "Sound of a crow cawing",
    "gull": "Sound of a seagull calling",
}
TARGETS.update({"canada goose": {"canada_goose"}, "jackdaw": {"jackdaw"}, "hooded crow": {"hooded_crow"}})
BIRD_KEYS = ["canada_goose", "jackdaw", "hooded_crow", "gull"]


def _feat(x):
    """transformers 4.x returns a tensor, 5.x may return a ModelOutput."""
    if torch.is_tensor(x):
        return x
    for k in ("pooler_output", "text_embeds", "audio_embeds"):
        v = getattr(x, k, None)
        if v is not None:
            return v
    return x[0]


class BioLingual:
    def __init__(self, device: str | None = None):
        from transformers import ClapModel, ClapProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ClapModel.from_pretrained(MODEL_ID).to(self.device).eval()
        self.proc = ClapProcessor.from_pretrained(MODEL_ID)

    @torch.no_grad()
    def text(self, texts: list[str]) -> torch.Tensor:
        t = self.proc.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        e = _feat(self.model.get_text_features(**t))
        return torch.nn.functional.normalize(e, dim=-1)

    @torch.no_grad()
    def audio(self, waves: list[np.ndarray], batch: int = 16) -> torch.Tensor:
        out = []
        for i in range(0, len(waves), batch):
            fe = self.proc.feature_extractor(waves[i:i + batch], sampling_rate=SR, return_tensors="pt")
            fe = {k: v.to(self.device) for k, v in fe.items()}
            out.append(torch.nn.functional.normalize(_feat(self.model.get_audio_features(**fe)), dim=-1))
        return torch.cat(out)

    def logit_scale(self) -> float:
        s = getattr(self.model, "logit_scale_a", None)
        return float(s.detach().exp()) if s is not None else 100.0


def load_wave(path: Path, max_s: float = 10.0) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True, duration=max_s)
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder of WAVs (recursive)")
    ap.add_argument("--out", required=True, help="scores CSV")
    ap.add_argument("--emb", default=None, help="optional .npz with embeddings")
    ap.add_argument("--species", default=None, help="target species for all files (else parsed from SYNTHETIC_ name)")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--labelset", default="default", choices=["default", "all"],
                    help="all = add bird labels (bird scalability test); default keeps mammal scores comparable")
    a = ap.parse_args()

    files = sorted(Path(a.dir).rglob("*.wav"))
    if a.max_files:
        files = files[: a.max_files]
    bl = BioLingual()
    labels = {**LABELS, **BIRD_LABELS} if a.labelset == "all" else LABELS
    animal_keys = ANIMAL_KEYS + BIRD_KEYS if a.labelset == "all" else ANIMAL_KEYS
    keys = list(labels)
    T = bl.text([labels[k] for k in keys])
    waves = [load_wave(f) for f in files]
    A = bl.audio(waves)
    P = (bl.logit_scale() * A @ T.T).softmax(dim=-1).cpu().numpy()
    animal_idx = [keys.index(k) for k in animal_keys]
    rows = []
    for f, p in zip(files, P):
        sp = a.species
        if sp is None and f.name.startswith("SYNTHETIC_"):
            sp = f.name.split("_")[1].replace("-", " ")
        elif sp is None and f.parent.name.replace("_", " ") in TARGETS:
            sp = f.parent.name.replace("_", " ")
        top = keys[int(p.argmax())]
        top_animal = animal_keys[int(np.argmax(p[animal_idx]))]
        tgt = {k for k in TARGETS.get(sp or "", set()) if k in keys}
        rows.append({"file": str(f.relative_to(a.dir)), "species": sp, "top1": top, "top1_animal": top_animal,
                     "target_p": float(sum(p[keys.index(k)] for k in tgt)) if tgt else np.nan,
                     "target_top1_animal": top_animal in tgt if tgt else np.nan,
                     **{f"p_{k}": float(v) for k, v in zip(keys, p)}})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    if a.emb:
        np.savez(a.emb, files=np.array([r["file"] for r in rows]), emb=A.cpu().numpy())
    print(df.groupby("species", dropna=False)[["target_p", "target_top1_animal"]].mean(numeric_only=False).round(3))
    print(df["top1"].value_counts().to_string())


if __name__ == "__main__":
    main()
