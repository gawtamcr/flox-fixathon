#!/usr/bin/env python3
"""Preference pairs from the model's own generations, ranked by an independent bioacoustic reward.

Reward = BioLingual probability of the requested species
       + 0.5 if the detected call count equals the requested count (+0.25 if off by one).
For each prompt: chosen = highest reward, reject = lowest, kept if the gap >= --min-gap.
(TangoFlux's own CRPO ranks by CLAP; here the ranker is an animal-sound model + a call counter.)

  python Code/gen/make_dpo_pairs.py prompts --out Code/gen/prompts_dpo.csv        # from train captions
  # generate.py -> ../out/dpo_gen ; biolingual.py ; controllability.py   (see run_dpo.sh)
  python Code/gen/make_dpo_pairs.py pairs --gen ../out/dpo_gen --out Dataset/processed/tf_data/dpo_train.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def prompts(a) -> None:
    rng = random.Random(0)
    items = json.load(open(ROOT / "Dataset" / "processed" / "tf_data" / "train.json"))
    by_sp: dict[str, list] = {}
    for e in items:
        c = e["captions"]
        m = re.match(r"^(roe deer|red deer|grey wolf) \| ([a-z ]+) \| count: (\d+)", c)
        if m:
            by_sp.setdefault(m.group(1), []).append((c, m.group(2), int(m.group(3)), float(e["duration"])))
    rows = []
    for sp, n in (("roe deer", a.n_roe), ("red deer", a.n_red), ("grey wolf", a.n_wolf)):
        pool = list({c: (c, call, k, d) for c, call, k, d in by_sp.get(sp, [])}.values())
        rng.shuffle(pool)
        for i, (c, call, k, d) in enumerate(pool[:n]):
            rows.append({"id": f"{sp.split()[0][:3]}{i:03d}", "species": sp, "call": call.replace(" ", "-"),
                         "prompt": c, "duration": round(min(10.0, max(3.0, d)), 2), "count": k})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} prompts → {a.out}")


def pairs(a) -> None:
    g = Path(a.gen)
    m = pd.read_csv(g / "manifest.csv").merge(pd.read_csv(g / "biolingual.csv")[["file", "target_p"]], on="file") \
        .merge(pd.read_csv(g / "controllability.csv")[["file", "det_count"]], on="file")
    err = (m["det_count"] - m["count"]).abs()
    m["reward"] = m["target_p"] + 0.5 * (err == 0) + 0.25 * (err == 1)
    out, gaps = [], []
    for pid, grp in m.groupby("id"):
        grp = grp.sort_values("reward")
        lo, hi = grp.iloc[0], grp.iloc[-1]
        gaps.append(hi["reward"] - lo["reward"])
        if hi["reward"] - lo["reward"] >= a.min_gap:
            out.append({"captions": hi["prompt"], "chosen": str(g / hi["file"]), "reject": str(g / lo["file"]),
                        "duration": float(hi["duration"])})
    json.dump(out, open(a.out, "w"))
    print(f"{len(out)} pairs from {m['id'].nunique()} prompts (median reward gap {pd.Series(gaps).median():.2f}) → {a.out}")
    print(m.groupby("species")["reward"].describe().round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--out", default=str(ROOT / "Code" / "gen" / "prompts_dpo.csv"))
    p.add_argument("--n-roe", type=int, default=100)
    p.add_argument("--n-red", type=int, default=50)
    p.add_argument("--n-wolf", type=int, default=50)
    q = sub.add_parser("pairs")
    q.add_argument("--gen", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--min-gap", type=float, default=0.3)
    a = ap.parse_args()
    prompts(a) if a.cmd == "prompts" else pairs(a)


if __name__ == "__main__":
    main()
