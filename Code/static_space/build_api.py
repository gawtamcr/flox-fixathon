#!/usr/bin/env python3
"""Static, CORS-open JSON API for the Djurovision backend, served from the static HF Space.

  https://gawtam-fox-prototype.static.hf.space/api/v1/index.json     endpoints, links, SYNTHETIC notice
                                                    /clips.json      every clip (AI + real), audio URLs on the HF dataset
                                                    /results.json    headline metrics with n and caveats
                                                    /compose.json    tap-to-compose sounds (absolute URLs)
                                                    /figures.json    figures with captions + alt text
Run from build_space.py (or alone):  .venv/bin/python -I Code/static_space/build_api.py
"""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "Dataset" / "processed"
OUT = P / "static_space"
SITE = "https://gawtam-fox-prototype.static.hf.space"
DATASET = "https://huggingface.co/datasets/Gawtam/fixathon/resolve/main/"
NOTICE = ("Clips with synthetic=true are AI-generated (SYNTHETIC), not recordings of animals; never present them as real "
          "observations. Real clips are held-out iNaturalist recordings, credited per clip.")
MODEL = {  # set -> short model label used by the website
    "pack_v0s": "zero-shot", "ctrl_v0s": "zero-shot", "ctrl_birds_zs": "zero-shot",
    "ctrl_v1e10s": "fine-tuned", "pack_v1": "fine-tuned", "ctrl_final": "fine-tuned",
    "pack_v1_amb": "fine-tuned + real ambience", "ctrl_birds6e3": "fine-tuned 6-species", "real": "real recording",
}
GROUP = {"roe deer": "farm-wildlife", "red deer": "farm-wildlife", "grey wolf": "farm-wildlife",
         "canada goose": "birds", "jackdaw": "birds", "hooded crow": "birds"}


def num(x):
    try:
        v = float(x)
        return None if v != v else (int(v) if v.is_integer() else round(v, 3))
    except (TypeError, ValueError):
        return None


def clips() -> list[dict]:
    m = pd.read_csv(P / "hf_dataset" / "metadata.csv")
    out = []
    for r in m.to_dict("records"):
        fn = str(r["file_name"])
        syn = str(r["synthetic"]) == "True"
        rid = None
        mm = re.match(r"SYNTHETIC_[^_]+_[^_]+_[^_]+_(.+)_s\d+\.wav$", Path(fn).name)
        if mm:
            rid = mm.group(1)
        out.append({
            "id": Path(fn).stem, "synthetic": syn, "label": "SYNTHETIC" if syn else "REAL", "set": r["set"],
            "model": MODEL.get(r["set"], r["model"] if syn else "real recording"), "model_detail": r["model"] if syn else "",
            "species": r["species"], "group": GROUP.get(r["species"], "other"), "call": r["call"],
            "prompt": r["prompt"] if isinstance(r["prompt"], str) else "", "request_id": rid, "seed": num(r["seed"]),
            "request": {"count": num(r["requested_count"]), "interval_s": num(r["requested_interval_s"]),
                        "distance": r["requested_distance"] if isinstance(r["requested_distance"], str) else None},
            "checker": {"top_label": r["biolingual_top1"] if isinstance(r["biolingual_top1"], str) else None,
                        "species_score": num(r["biolingual_species_score"])},
            "detected_calls": num(r["detected_calls"]), "audio_url": DATASET + fn,
            "license": r["license"], "attribution": r["attribution"] if isinstance(r["attribution"], str) else "",
            "source_url": r["source_url"] if isinstance(r["source_url"], str) else "",
        })
    return out


RESULTS = {
    "summary": "Fine-tuning a text-to-audio model on ~1,100 open field recordings makes prompts steer species and call "
               "count; with the background level matched, listeners could not reliably tell our calls from real ones.",
    "controllability": {
        "what": "24 prompts x 4 seeds = 96 clips per model; species judged by BioLingual (independent), counts by an energy detector",
        "roe_deer_heard_as_roe_deer": {"zero_shot": 0.0, "fine_tuned": 0.56, "n": 72, "note": "zero-shot sounded like a dog bark"},
        "roe_deer_count_within_1": {"zero_shot": 0.58, "fine_tuned": 0.76, "n": 72},
        "roe_deer_count_exact": {"zero_shot": 0.26, "fine_tuned": 0.35, "n": 72},
        "wolf_heard_as_wolf": {"zero_shot": 0.88, "fine_tuned": 1.0, "n": 24},
        "validation_loss_real_audio": {"zero_shot": 1.338, "fine_tuned": 1.012},
        "tempo": "numeric intervals ignored (corr 0.1); tempo words partly work: 'slow' 2.05 s vs 'fast' 1.67 s between barks",
    },
    "variation": {"within_prompt_distance": 0.26, "real_vs_real_distance": 0.39, "near_copies_roe_deer": 0.03,
                  "near_copies_expected": 0.05, "near_copies_wolf": 0.33,
                  "note": "variants of one prompt differ ~2/3 as much as two real recordings: genuine variants, not copies"},
    "listening_test": {
        "design": "7 named pairs per listener (roe deer x2, red deer, wolf, Canada goose, jackdaw, hooded crow); one held-out "
                  "real recording + one AI clip each; background level matched within each pair (<= 0.6 dB)",
        "listeners": 11, "experts": 3, "pairs": 54, "picked_real": 26, "picked_real_rate": 0.48, "ci95": [0.35, 0.61],
        "chance": 0.5, "experts_rate": 0.44, "pilot_zero_shot_unmatched": {"picked_real": 10, "pairs": 10},
        "by_species": {"roe deer": [7, 13], "red deer": [4, 8], "grey wolf": [2, 8], "canada goose": [5, 7],
                       "hooded crow": [4, 8], "jackdaw": [4, 10]},
        "caveat": "small sample; AI clips were the checker's best per species; humans are not deer (field trial needed)",
    },
    "ambience": {"roe_deer": {"real": [24.7, 1.09], "fine_tuned": [24.1, 2.38], "with_real_ambience": [23.0, 1.24]},
                 "grey_wolf": {"real": [14.2, 0.78], "fine_tuned": [15.8, 0.65], "with_real_ambience": [15.2, 0.72]},
                 "units": ["peak-to-background dB", "background spectral centroid kHz"]},
    "birds": {
        "what": "3 airport / bird-strike species added end to end (download -> trained 6-species model) in 50 minutes on one GPU",
        "heard_as_species": {"canada goose": {"zero_shot": 0.19, "six_species": 0.56, "real_recordings": 0.85},
                             "hooded crow": {"zero_shot": 0.44, "six_species": 0.84, "real_recordings": 0.63},
                             "jackdaw": {"zero_shot": 0.0, "six_species": 0.0, "real_recordings": 0.86}},
        "deer_after_adding_birds": {"roe_heard_as_roe": [0.56, 0.89], "roe_count_within_1": [0.76, 0.81],
                                    "wolf_count_within_1": [0.96, 0.79]},
        "note": "goose and crow learned, jackdaw not; deer did not get worse",
    },
    "limits": ["tempo only partly controllable", "red deer often heard as roe deer (75 training clips)",
               "jackdaw not learned", "wolf copy risk (33 % flagged)", "small listening test; no animal field trial yet",
               "TangoFlux weights and most data are non-commercial: client trials are research pilots"],
}

FIGS = [
    ("architecture.png", "Architecture: training data -> fine-tuned flow transformer (TangoFlux) -> independent checks",
     "Pipeline diagram: field recordings, call detection, species check and score-tag captions fine-tune the flow transformer; text encoder and audio decoder frozen; outputs are checked for species, count, background and by human listeners"),
    ("ctrl_v0s.png", "Count control before: zero-shot TangoFlux", "Requested vs detected call count, zero-shot model, SYNTHETIC audio"),
    ("ctrl_v1e10s.png", "Count control after: fine-tuned", "Requested vs detected call count, fine-tuned model, SYNTHETIC audio"),
    ("listening_test_v2.png", "Listening test: listeners picked the real recording 48 % of the time (chance = 50 %)",
     "Bar chart of listeners picking the real recording per species, overall 48 percent"),
    ("acoustics_real_vs_gen.png", "Background noise: generated vs real recordings",
     "Background level and spectrum of real, zero-shot, fine-tuned, denoised and ambience-mixed SYNTHETIC audio"),
    ("ctrl_birds_zs.png", "Birds, count control: zero-shot", "Bird requested vs detected count, zero-shot, SYNTHETIC audio"),
    ("ctrl_birds6e3.png", "Birds, count control: our 6-species model", "Bird requested vs detected count, 6-species model, SYNTHETIC audio"),
]


def main() -> None:
    api = OUT / "api" / "v1"
    api.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    c = clips()
    comp = json.load(open(P / "compose_assets" / "compose.json"))
    for sp in comp.values():
        for g in sp["grains"]:
            g["url"] = f"{SITE}/compose/{g['file']}"
        for b in sp["beds"]:
            b["url"] = f"{SITE}/compose/{b['file']}"
    shutil.copy(ROOT / "Files" / "figures" / "architecture.png", OUT / "img" / "architecture.png")
    figs = [{"file": f, "url": f"{SITE}/img/{f}", "caption": cap, "alt": alt} for f, cap, alt in FIGS
            if (OUT / "img" / f).exists()]
    index = {
        "name": "Djurovision: Eurovision gone wild", "project": "Controllable, never-repeating AI animal calls (Norrsken Fixathon 2026, Flox track)",
        "version": "v1", "generated": now, "notice": NOTICE,
        "endpoints": {k: f"{SITE}/api/v1/{k}.json" for k in ("clips", "results", "compose", "figures")},
        "counts": {"clips": len(c), "synthetic": sum(x["synthetic"] for x in c), "real": sum(not x["synthetic"] for x in c)},
        "species": sorted({x["species"] for x in c}), "models": sorted({x["model"] for x in c}),
        "links": {"prototype": SITE, "listening_test": f"{SITE}/test.html", "compose_demo": f"{SITE}/#compose",
                  "github": "https://github.com/gawtamcr/flox-fixathon", "samples": "https://huggingface.co/datasets/Gawtam/fixathon"},
    }
    for name, obj in (("index", index), ("clips", {"notice": NOTICE, "clips": c}), ("results", {**RESULTS, "generated": now}),
                      ("compose", {"notice": NOTICE, "species": comp}), ("figures", {"figures": figs})):
        json.dump(obj, open(api / f"{name}.json", "w"), ensure_ascii=False, indent=1)
    print(f"api/v1: {len(c)} clips ({index['counts']['synthetic']} synthetic), {len(figs)} figures, {len(comp)} composer species")


if __name__ == "__main__":
    main()
