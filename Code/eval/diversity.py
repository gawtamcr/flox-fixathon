#!/usr/bin/env python3
"""Variation without losing identity (the anti-habituation metric) + realism distance.

Uses BioLingual embeddings (Code/eval/biolingual.py --emb):
  - within-prompt diversity: mean pairwise cosine distance between seeds of the same prompt,
    compared with real-vs-real distance between clips of the same species;
  - copy check: nearest-neighbour distance from each generated clip to the TRAINING clips,
    compared with real held-out (test) clips -> train. Much smaller = memorising;
  - Fréchet BioLingual Distance (FAD-style) generated vs real test clips, with real train vs test as reference;
  - species top-1 rate from the zero-shot scores.

  python -I Code/eval/diversity.py --gen out/pack_v0 --real Dataset/processed/clips --captions Dataset/processed/tf_data/clips_captioned.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg


def cos_d(A, B):
    return 1 - A @ B.T


def frechet(A, B):
    mu1, mu2 = A.mean(0), B.mean(0)
    s1, s2 = np.cov(A, rowvar=False), np.cov(B, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="folder with manifest.csv, emb.npz, biolingual.csv")
    ap.add_argument("--real", required=True, help="clips folder with emb.npz")
    ap.add_argument("--captions", required=True, help="clips_captioned.csv (species, split, clip)")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    g = np.load(Path(a.gen) / "emb.npz", allow_pickle=True)
    r = np.load(Path(a.real) / "emb.npz", allow_pickle=True)
    man = pd.read_csv(Path(a.gen) / "manifest.csv").set_index("file")
    sc = pd.read_csv(Path(a.gen) / "biolingual.csv").set_index("file")
    cap = pd.read_csv(a.captions).set_index("clip")
    gidx = {f: i for i, f in enumerate(g["files"])}
    ridx = {f: i for i, f in enumerate(r["files"])}
    rng = np.random.default_rng(0)
    out = []
    for sp in man["species"].unique():
        gm = man[man["species"] == sp]
        G = g["emb"][[gidx[f] for f in gm.index if f in gidx]]
        rc = cap[cap["species"] == sp]
        tr = r["emb"][[ridx[f] for f in rc[rc["split"] == "train"].index if f in ridx]]
        te = r["emb"][[ridx[f] for f in rc[rc["split"] == "test"].index if f in ridx]]
        within = []
        for _, grp in gm.groupby("id"):
            E = g["emb"][[gidx[f] for f in grp.index if f in gidx]]
            if len(E) > 1:
                D = cos_d(E, E)
                within.append(D[np.triu_indices(len(E), 1)].mean())
        pairs = rng.choice(len(tr), size=(min(2000, len(tr) * 4), 2))
        real_real = float(np.mean([1 - tr[i] @ tr[j] for i, j in pairs if i != j]))
        nn_gen = cos_d(G, tr).min(1)
        nn_test = cos_d(te, tr).min(1) if len(te) else np.array([np.nan])
        row = {"species": sp, "model": a.label, "n_gen": len(G),
               "within_prompt_div": float(np.mean(within)) if within else np.nan, "real_real_div": real_real,
               "nn_to_train_gen": float(np.median(nn_gen)), "nn_to_train_realtest": float(np.median(nn_test)),
               "frac_gen_closer_than_p5_test": float((nn_gen < np.percentile(nn_test, 5)).mean()) if len(te) > 3 else np.nan,
               "species_top1": float(sc.loc[[f for f in gm.index if f in sc.index], "target_top1_animal"].astype(float).mean())}
        if len(G) > 10 and len(te) > 10:
            row["frechet_gen_vs_test"] = frechet(G, te)
            row["frechet_train_vs_test"] = frechet(tr, te)
        out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(Path(a.gen) / "diversity.csv", index=False)
    print(df.round(3).T.to_string())


if __name__ == "__main__":
    main()
