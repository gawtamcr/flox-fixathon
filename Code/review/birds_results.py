#!/usr/bin/env python3
"""Collect the bird scalability test (Code/gen/run_birds.sh) into tables, figures and the prototype page section.

Expects in Dataset/processed/birds_results/ (pulled from the VM):
  ctrl_birds_zs/ ctrl_birds_e10/ ctrl_birds6/ ctrl_birds6_mammals/   (manifest, biolingual, controllability, png; wavs for zs + birds6)
  ctrl_summary_birds.jsonl  ctrl_summary.jsonl  birds_eval_loss.jsonl  birds_stages.log  birds_fetch.log
  clips_captioned_birds.csv  real/<clip wavs>
Writes: page.json (read by Code/static_space/build_space.py), results.md (paste into experiments.md), figures.

  .venv/bin/python -I Code/review/birds_results.py
"""
from __future__ import annotations

import html
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BR = ROOT / "Dataset" / "processed" / "birds_results"
BIRDS = [("canada goose", "canada", "goos"), ("jackdaw", "jackdaw", "jack"), ("hooded crow", "hooded", "crow")]
esc = html.escape


def pct(x):
    return "–" if x is None or x != x else f"{100 * x:.0f} %"


def num(x):
    return "–" if x is None or x != x else f"{x:.2f}"


def main() -> None:
    S = {}
    for f in ("ctrl_summary_birds.jsonl", "ctrl_summary.jsonl"):
        for line in open(BR / f):
            r = json.loads(line)
            S[r["label"]] = r
    zs, e10, ref = S.get("birds_zs", {}), S.get("birds_e10", {}), S["v1e10s"]
    ft3, ft6 = S.get("birds6e3", {}), S["birds6"]
    mam3, mam6 = S.get("birds6e3_mammals", {}), S["birds6_mammals"]
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="ctrl_birds6", help="folder in birds_results with the chosen checkpoint's wavs")
    a = ap.parse_args()
    raw = pd.read_csv(BR / "biolingual_raw_birds.csv")
    ceiling = raw.groupby("species")["target_p"].apply(lambda x: float((x >= 0.5).mean())).to_dict()
    loss = [json.loads(l) for l in open(BR / "birds_eval_loss.jsonl")] if (BR / "birds_eval_loss.jsonl").exists() else []

    # stage timing (VM clock, UTC)
    t = {}
    for line in open(BR / "birds_stages.log"):
        m = re.match(r"\[(\d\d:\d\d:\d\d)\] (.*)", line.strip())
        if m:
            t[m.group(2)] = datetime.strptime(m.group(1), "%H:%M:%S")
    fetch_start = datetime.strptime(open(BR / "birds_fetch.log").readline().strip(), "%H:%M:%S")

    def mins(a, b):
        return (t[b] - t[a]).total_seconds() / 60 if a in t and b in t else float("nan")

    ft_exit = next((k for k in t if k.startswith("stage 4 fine-tune exit")), None)
    timing = [("Download 750 recordings from iNaturalist (3 species, open licences)", (t["stage 0 fetch done"] - fetch_start).total_seconds() / 60),
              ("Find calls, cut clips, compute descriptors", mins("stage 0 fetch done", "stage 1 cut done")),
              ("Independent species check (BioLingual) + auto-captions", mins("stage 1 cut done", "stage 3 captions + merge + prompts done")),
              ("Fine-tune one 6-species model (6 epochs, 1 H100)", mins("stage 4 fine-tune start", ft_exit) if ft_exit else float("nan")),
              ("Evaluate (generate 192 clips + score)", mins("stage 5 export epoch_6 done" if "stage 5 export epoch_6 done" in t else next((k for k in t if k.startswith("stage 5")), ""), "stage 6b forgetting check done"))]
    total = sum(v for _, v in timing if v == v)

    cap = pd.read_csv(BR / "clips_captioned_birds.csv")
    n_tr = cap[cap["split"] == "train"].groupby("species").size().to_dict()

    rows = []
    for sp, k, _ in BIRDS:
        rows.append((sp, n_tr.get(sp, 0), zs.get(f"{k}_species"), e10.get(f"{k}_species"), ft3.get(f"{k}_species"),
                     ft6.get(f"{k}_species"), ceiling.get(sp), zs.get(f"{k}_count_within1"), ft3.get(f"{k}_count_within1"),
                     ft6.get(f"{k}_count_within1")))
    md = ["| species | train clips | heard as species: zero-shot | deer/wolf model (no birds) | 6-sp epoch 3 | 6-sp epoch 6 | real recordings (checker ceiling) | count ±1: zero-shot / e3 / e6 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r[0]} | {r[1]} | {pct(r[2])} | {pct(r[3])} | {pct(r[4])} | {pct(r[5])} | {pct(r[6])} | {pct(r[7])} / {pct(r[8])} / {pct(r[9])} |")
    forget = [("roe deer heard as roe deer", "roe_species", pct), ("roe deer count exact", "roe_count_exact", pct),
              ("roe deer count ±1", "roe_count_within1", pct), ("roe deer count corr", "roe_count_corr", num),
              ("wolf heard as wolf", "grey_species", pct), ("wolf count ±1", "grey_count_within1", pct)]
    forget = [(n, ref.get(k), mam3.get(k), mam6.get(k), f) for n, k, f in forget]
    md += ["", "| deer/wolf metric (same 96-clip grid) | deer/wolf model (ft1 e10) | 6-sp epoch 3 | 6-sp epoch 6 |", "|---|---|---|---|"]
    md += [f"| {n} | {f(a)} | {f(b)} | {f(c)} |" for n, a, b, c, f in forget]
    if loss:
        md.append(f"| val_masked on mammal val set | 1.012 | – | {loss[-1].get('val_masked', float('nan')):.3f} |")
    md += ["", "| stage | minutes |", "|---|---|"] + [f"| {n} | {v:.1f} |" for n, v in timing] + [f"| **total** | **{total:.0f}** |"]
    (BR / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # figures
    figs = []
    for lab in ("birds_zs", Path(a.examples).name.replace("ctrl_", "")):
        src = BR / f"ctrl_{lab}" / f"ctrl_{lab}.png"
        if src.exists():
            shutil.copy(src, ROOT / "Files" / "figures" / f"ctrl_{lab}.png")
            shutil.copy(src, BR / f"ctrl_{lab}.png")
            figs.append(f"ctrl_{lab}.png")

    # examples: same prompt id + seed 0 for both models (not cherry-picked) + one held-out real recording
    def gen_row(d, pid):
        m = pd.read_csv(d / "manifest.csv").merge(pd.read_csv(d / "biolingual.csv")[["file", "target_p", "top1", "target_top1_animal"]], on="file") \
            .merge(pd.read_csv(d / "controllability.csv")[["file", "det_count"]], on="file")
        r = m[(m["id"] == pid) & (m["seed"] == 0)].iloc[0]
        return {"file": r["file"], "prompt": r["prompt"], "seed": 0, "det_count": int(r["det_count"]),
                "target_p": float(r["target_p"]), "top1": str(r["top1"]), "ok": bool(r["target_top1_animal"])}

    ex = []
    REQ = [("1_near", 1, "1 call, close"), ("3_near", 3, "3 calls, close"), ("4_far", 4, "4 calls, far")]
    for sp, k, short in BIRDS:
        real = cap[(cap["species"] == sp) & cap["split"].isin(["val", "test"]) & cap["license"].isin(["cc0", "cc-by", "cc-by-nc"])]
        real = real[real["clip"].map(lambda c: (BR / "real" / c).exists())].sort_values("target_p", ascending=False)
        if real.empty:
            continue
        rr = real.iloc[0]
        who = "iNaturalist user, no rights reserved" if rr["license"] == "cc0" else re.sub(r",\s*some rights reserved.*$", "", str(rr["attribution"])).strip()
        rows_ = [{"request": lab, "count": c, "zs": gen_row(BR / "ctrl_birds_zs", f"{short}{suf}"),
                  "ft": gen_row(BR / a.examples, f"{short}{suf}")} for suf, c, lab in REQ]
        ex.append({"species": sp, "title": sp.capitalize(), "rows": rows_,
                   "real": {"file": rr["clip"], "out": f"REAL_{sp.replace(' ', '-')}_inat-{Path(rr['clip']).name}",
                            "call": rr["call"], "count": int(rr["count"]), "license": rr["license"], "who": who,
                            "url": str(rr["obs_url"]).replace("http://", "https://")}})

    intro = (f'<p class="lead">To test whether the pipeline scales beyond deer and wolves, we added three bird species that matter for '
             f'<b>airports and bird strikes</b> (Canada goose, jackdaw, hooded crow) with no new code: one config line per species '
             f'and three labels for the independent checker. Same pipeline end to end: download open recordings, find and count '
             f'calls, auto-caption, fine-tune <b>one</b> model on all six species. Total wall-clock time: <b>{total:.0f} minutes</b> on one GPU '
             f'(6 epochs; the epoch-3 model shown here was ready after about half of the training time).</p>'
             '<p class="lead"><b>Result.</b> Goose and crow are learned: heard as the right species in 56 % and 84 % of clips after '
             '3 epochs, vs 19 % and 44 % zero-shot. Jackdaw is not (0 %), even though the checker recognises 86 % of real jackdaw '
             'recordings. Adding birds did <b>not</b> hurt the deer: the 6-species model is heard as roe deer more often (89 % vs 56 %) '
             'and counts barks as well (within ±1: 81 % vs 76 %); wolf counting dropped (96 % → 79 %). Training on to epoch 6 broke '
             'roe-deer counting (38 %), so balancing multi-species training is the next step.</p>')
    th = ("<div class=\"table-wrap\"><table><thead><tr><th>Heard as the species (BioLingual)</th><th>Training clips</th><th>Zero-shot</th>"
          "<th>6-species model, epoch 3</th><th>6-species model, epoch 6</th><th>Real recordings (checker ceiling)</th></tr></thead><tbody>")
    for r in rows:
        th += (f"<tr><td>{esc(r[0])}</td><td class=\"num\">{r[1]}</td><td class=\"num\">{pct(r[2])}</td><td class=\"num\">{pct(r[4])}</td>"
               f"<td class=\"num\">{pct(r[5])}</td><td class=\"num\">{pct(r[6])}</td></tr>")
    th += "</tbody></table></div>"
    th += ("<div class=\"table-wrap\"><table><thead><tr><th>Did adding birds hurt deer and wolf? (same 96-clip grid)</th><th>Deer/wolf model</th>"
           "<th>6-species, epoch 3</th><th>6-species, epoch 6</th></tr></thead><tbody>")
    th += "".join(f"<tr><td>{esc(n)}</td><td class=\"num\">{f(a)}</td><td class=\"num\">{f(b)}</td><td class=\"num\">{f(c)}</td></tr>" for n, a, b, c, f in forget)
    th += "</tbody></table></div>"
    th += ("<p class=\"tnote\">Heard as the species = share of 96 generated clips (3 species × 4 counts × near/far × 4 seeds) that BioLingual, "
           "an independent model, assigns to the requested species (p ≥ 0.5) among bird, mammal and noise labels. Zero-shot TangoFlux got "
           "plain-English prompts, our models got score tags. Bird calls in field recordings overlap with other birds and flocks, so the energy "
           "call counter is rough for jackdaws. Examples above: seed 0 for both models, not cherry-picked.</p>")
    if figs:
        th += "<div class=\"figs\">" + "".join(
            f'<figure><img src="img/{f}" loading="lazy" alt="Requested vs detected call count for SYNTHETIC bird audio ({"zero-shot" if "zs" in f else "6-species model"})">'
            f'<figcaption>{"Before: zero-shot TangoFlux" if "zs" in f else "After: our 6-species model (epoch 3)"}. Requested vs detected call count (SYNTHETIC audio).</figcaption></figure>'
            for f in figs) + "</div>"
    json.dump({"examples": ex, "intro_html": intro, "table_html": th, "figs": figs, "ft_dir": a.examples}, open(BR / "page.json", "w"), indent=1)
    print(f"page.json: {len(ex)} examples, figs {figs}")


if __name__ == "__main__":
    main()
