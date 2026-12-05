#!/usr/bin/env python3
"""Analyse listening-study responses (JSONL from the HF Space / results dataset).

  python -I Code/eval/analyze_study.py --responses <folder with *.jsonl> --fig Files/figures/study.png
Pairs: % of trials where listeners picked the real recording (50% = indistinguishable), Wilson 95% CI,
two-sided binomial test vs 50%, split by model (v0 zero-shot / v1 fine-tuned), species and expert flag.
Singles: realism 1-5 and species-ID accuracy, real vs synthetic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ANIMAL = {"grey wolf": "Wolf", "roe deer": "Roe deer", "red deer": "Red deer"}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarize(g: pd.DataFrame) -> pd.Series:
    k, n = int(g["correct"].sum()), len(g)
    lo, hi = wilson(k, n)
    return pd.Series({"n": n, "listeners": g["sid"].nunique(), "picked_real": k / n if n else np.nan,
                      "ci_lo": lo, "ci_hi": hi, "p_vs_50": binomtest(k, n, 0.5).pvalue if n else np.nan})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--fig", default=None)
    ap.add_argument("--version", default="v2", help="v2 = 7 named pairs with matched background (default); v1 = overnight pilot; all")
    a = ap.parse_args()
    rows = [json.loads(l) for f in sorted(Path(a.responses).rglob("*.jsonl")) for l in open(f) if l.strip()]
    df = pd.DataFrame(rows)
    df = df[df["sid"] != "selftest"]  # pipeline check row written at deploy time
    df["version"] = df["version"].fillna("v1") if "version" in df else "v1"
    print("sessions per version:", df.groupby("version")["sid"].nunique().to_dict())
    if a.version != "all":
        df = df[df["version"] == a.version]
    if df.empty:
        print(f"no responses for version {a.version} yet")
        return
    print(f"{len(df)} responses from {df['sid'].nunique()} sessions ({df.groupby('sid')['expert'].first().sum()} expert)")
    pr = df[df["kind"] == "pair"].copy()
    pr["correct"] = pr["correct"].astype(bool)
    print("\n== Real-vs-synthetic (2AFC): fraction picking the REAL clip")
    print(summarize(pr).round(3).to_string())
    for by in ("model", "species", "expert"):
        print(f"\n-- by {by}")
        print(pr.groupby(by).apply(summarize).round(3).to_string())
    si = df[df["kind"] == "single"].copy()
    if len(si):
        si["src"] = np.where(si["is_real"], "real", "synthetic " + si["model"].astype(str))
        si["id_ok"] = si.apply(lambda r: r["animal"] == ANIMAL.get(r["species"]), axis=1)
        print("\n== Single clips: realism (1-5) and species-ID accuracy")
        print(si.groupby("src").agg(n=("realism", "size"), realism=("realism", "mean"), species_id=("id_ok", "mean")).round(2).to_string())
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        by = "species" if pr["model"].nunique() == 1 else "model"
        s = pr.groupby(by).apply(summarize)
        fig, ax = plt.subplots(figsize=(1.2 * len(s) + 2, 3.6))
        x = np.arange(len(s))
        ax.bar(x, s["picked_real"], color="#4C78A8")
        ax.errorbar(x, s["picked_real"], yerr=[s["picked_real"] - s["ci_lo"], s["ci_hi"] - s["picked_real"]], fmt="none", c="k", capsize=4)
        ax.axhline(0.5, ls="--", c="grey")
        ax.text(len(s) - 0.5, 0.51, "chance = indistinguishable", ha="right", fontsize=7, color="grey")
        ax.set_xticks(x, [f"{m}\n(n={int(n)})" for m, n in zip(s.index, s["n"])])
        ax.set_ylim(0, 1)
        ax.set_ylabel("listeners picking the real recording")
        ax.set_title(f"Real vs SYNTHETIC ({a.version}), {pr['sid'].nunique()} listeners (95% CI)", fontsize=9)
        fig.tight_layout()
        fig.savefig(a.fig, dpi=130)
        print(f"figure → {a.fig}")


if __name__ == "__main__":
    main()
