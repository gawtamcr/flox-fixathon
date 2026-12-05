#!/usr/bin/env python3
"""Write the controllability prompt grid twice, with identical ids and requested values:
  - prompts_ctrl_score.csv   score-tag captions (training format, for the fine-tuned model)
  - prompts_ctrl_natural.csv natural-language prompts (best shot for the zero-shot model)

  python -I Code/eval/make_ctrl_prompts.py --out Code/gen
"""
import argparse
import csv
from pathlib import Path

WORDS = {1: "once", 2: "twice", 3: "three times", 4: "four times", 5: "five times", 6: "six times"}


def rows():
    for count in (1, 2, 3, 4, 5):
        for interval in (1.0, 2.0):
            if count == 1 and interval == 2.0:
                continue
            for dist in ("near", "far"):
                dur = min(10.0, max(4.0, (count - 1) * interval + 2.5))
                score = f"roe deer | alarm bark | count: {count}"
                if count > 1:
                    score += f" | interval: {interval:.1f} s"
                score += f" | call length: 0.4 s | distance: {dist} | background: quiet"
                nat = f"A roe deer barks {WORDS[count]}"
                if count > 1:
                    nat += f", about {interval:g} second{'s' if interval != 1 else ''} apart"
                nat += ", close by" if dist == "near" else ", far away in the distance"
                nat += ", in a quiet forest"
                yield {"id": f"rc{count}_{interval:g}_{dist}", "species": "roe deer", "call": "alarm-bark",
                       "score": score, "natural": nat, "duration": dur, "count": count,
                       "interval": interval if count > 1 else "", "distance": dist}
    for count in (1, 2, 3):
        for dist in ("near", "far"):
            dur = min(10.0, 4.0 + 3.0 * count)
            score = f"grey wolf | howl | count: {count} | call length: 2.5 s | distance: {dist} | background: quiet"
            nat = f"A wolf howls {WORDS[count]}" + (", close by" if dist == "near" else ", far away in the distance")
            yield {"id": f"wc{count}_{dist}", "species": "grey wolf", "call": "howl", "score": score, "natural": nat,
                   "duration": dur, "count": count, "interval": "", "distance": dist}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Code/gen")
    a = ap.parse_args()
    rs = list(rows())
    for kind in ("score", "natural"):
        p = Path(a.out) / f"prompts_ctrl_{kind}.csv"
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "species", "call", "prompt", "duration", "count", "interval", "distance"])
            w.writeheader()
            for r in rs:
                w.writerow({k: r[k] for k in ("id", "species", "call", "duration", "count", "interval", "distance")} | {"prompt": r[kind]})
        print(f"{p}: {len(rs)} prompts")


if __name__ == "__main__":
    main()
