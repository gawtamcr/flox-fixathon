#!/usr/bin/env python3
"""Deck figure for the listening test: share of listeners picking the REAL recording (95% Wilson CI),
v2 (our model, background matched per pair) overall + per species, with the v1 pilot (zero-shot, unmatched) as reference.

  python -I Code/eval/plot_listening.py --responses Dataset/processed/responses/vm --fig Files/figures/listening_test_v2.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--fig", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for f in sorted(Path(a.responses).glob("*.jsonl")) for l in open(f) if l.strip()]
    df = pd.DataFrame(rows)
    df = df[df["sid"] != "selftest"]
    pr = df[df["kind"] == "pair"].copy()
    pr["correct"] = pr["correct"].astype(bool)
    v2 = pr[pr["version"] == "v2"]
    v1 = pr[pr["version"].isna() & (pr["model"] == "v0")]
    items = [("Pilot: off-the-shelf model,\nbackground not matched", int(v1["correct"].sum()), len(v1), "#9a9a9a"),
             ("Our model, matched background:\nall pairs", int(v2["correct"].sum()), len(v2), "#1b64be")]
    for sp in ["roe deer", "red deer", "grey wolf", "canada goose", "hooded crow", "jackdaw"]:
        d = v2[v2["species"] == sp]
        if len(d):
            items.append((f"   {sp}", int(d["correct"].sum()), len(d), "#84b9f3"))
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    y = np.arange(len(items))[::-1]
    for yi, (lab, k, n, col) in zip(y, items):
        p = k / n
        lo, hi = wilson(k, n)
        ax.barh(yi, p, color=col, height=0.62)
        ax.plot([lo, hi], [yi, yi], color="#222", lw=1.3)
        ax.text(min(hi, 1) + 0.015, yi, f"{p:.0%}  ({k}/{n})", va="center", fontsize=9, color="#222")
    ax.axvline(0.5, ls="--", color="#444", lw=1)
    ax.set_ylim(-1.1, len(items) - 0.4)
    ax.text(0.5, -0.85, "50% = chance: people can't tell", ha="center", va="center", fontsize=8.5, color="#444",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_yticks(y, [i[0] for i in items], fontsize=9)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("listeners who picked the REAL recording (95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Can people tell real animal calls from AI (SYNTHETIC)?  {v2['sid'].nunique()} listeners, {len(v2)} pairs",
                 loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.fig, dpi=160)
    print(f"figure -> {a.fig}")


if __name__ == "__main__":
    main()
