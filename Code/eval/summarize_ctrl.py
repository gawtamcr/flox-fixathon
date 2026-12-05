#!/usr/bin/env python3
"""One JSON line of headline control metrics for a generated control-grid folder.

  python -I Code/eval/summarize_ctrl.py --gen ../out/ctrl_X --label X [--out summary.jsonl]
Needs manifest.csv, biolingual.csv, controllability.csv in --gen.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    g = Path(a.gen)
    df = pd.read_csv(g / "controllability.csv").merge(pd.read_csv(g / "biolingual.csv")[["file", "target_p", "top1"]], on="file")
    row = {"label": a.label, "n": len(df)}
    for sp, d in df.groupby("species"):
        k = sp.split()[0]
        row[f"{k}_species"] = round(float((d["target_p"] >= 0.5).mean()), 3)
        c = d.dropna(subset=["count"])
        if len(c):
            err = c["det_count"] - c["count"]
            row[f"{k}_count_exact"] = round(float((err == 0).mean()), 3)
            row[f"{k}_count_within1"] = round(float((err.abs() <= 1).mean()), 3)
            row[f"{k}_count_corr"] = round(float(np.corrcoef(c["count"], c["det_count"])[0, 1]), 3) if c["count"].nunique() > 1 else None
        iv = d[pd.to_numeric(d.get("interval"), errors="coerce").notna() & d["det_interval"].notna()]
        if len(iv) > 3:
            req = pd.to_numeric(iv["interval"])
            row[f"{k}_interval_corr"] = round(float(np.corrcoef(req, iv["det_interval"])[0, 1]), 3)
            row[f"{k}_interval_med"] = {str(r): round(float(m), 2) for r, m in iv.groupby(req)["det_interval"].median().items()}
        if "distance" in d and d["distance"].nunique() > 1:
            lv = d.groupby("distance")["det_level_db"].median()
            if {"near", "far"} <= set(lv.index):
                row[f"{k}_near_minus_far_db"] = round(float(lv["near"] - lv["far"]), 1)
    print(json.dumps(row))
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
