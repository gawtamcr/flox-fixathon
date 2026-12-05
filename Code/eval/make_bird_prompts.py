#!/usr/bin/env python3
"""Control grid for the bird scalability test: 3 species x count 1-4 x near/far (24 prompts).

Two files with identical ids and requested values (same idea as make_ctrl_prompts.py):
  prompts_ctrl_birds.csv          score-tag captions (training format, fine-tuned model)
  prompts_ctrl_birds_natural.csv  natural language (fair shot for the zero-shot model)
Interval and call length per species are the medians of the real bird training clips.

  python -I Code/eval/make_bird_prompts.py --captions Dataset/processed/tf_data_birds/clips_captioned.csv --out Code/gen
"""
import argparse
import csv
from pathlib import Path

import pandas as pd

WORDS = {1: "once", 2: "twice", 3: "three times", 4: "four times"}
NAT = {"canada goose": ("A Canada goose", "honks"), "jackdaw": ("A jackdaw", "calls"), "hooded crow": ("A hooded crow", "caws")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.captions)
    score, nat = [], []
    for sp, (who, verb) in NAT.items():
        d = df[(df["species"] == sp) & (df["split"] == "train")]
        if d.empty:
            print(f"{sp}: no training clips, skipped")
            continue
        call = d["call"].mode().iloc[0]
        iv = float(d.loc[d["count"] > 1, "interval_s"].median())
        iv = max(0.5, round(iv * 2) / 2)  # captions round intervals to 0.5 s
        cl = float(d["call_dur_s"].median())
        print(f"{sp}: call={call} interval={iv} s call length={cl:.1f} s ({len(d)} train clips)")
        for count in (1, 2, 3, 4):
            for dist in ("near", "far"):
                pid = f"{sp.split()[-1][:4]}{count}_{dist}"
                dur = round(min(10.0, max(4.0, (count - 1) * iv + 2.5)), 1)
                p = f"{sp} | {call} | count: {count}"
                if count > 1:
                    p += f" | interval: {iv:.1f} s"
                p += f" | call length: {cl:.1f} s | distance: {dist} | background: quiet"
                n = f"{who} {verb} {WORDS[count]}" + (", close by" if dist == "near" else ", far away in the distance")
                base = {"id": pid, "species": sp, "call": call.replace(" ", "-"), "duration": dur, "count": count,
                        "interval": iv if count > 1 else "", "distance": dist}
                score.append({**base, "prompt": p})
                nat.append({**base, "prompt": n + ", outdoors"})
    cols = ["id", "species", "call", "prompt", "duration", "count", "interval", "distance"]
    for name, rows in (("prompts_ctrl_birds.csv", score), ("prompts_ctrl_birds_natural.csv", nat)):
        with open(Path(a.out) / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} prompts -> {Path(a.out) / name}")


if __name__ == "__main__":
    main()
