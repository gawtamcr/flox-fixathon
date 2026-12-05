#!/usr/bin/env python3
"""Turn raw iNat recordings into captioned training clips for TangoFlux fine-tuning.

Stage 1 `cut`: segment calls (reusing Code/analysis/segment_calls.segment), group them into
bouts, cut 3-10 s windows, resample to 44.1 kHz and compute per-clip descriptors.
  python -I Code/data/build_clips.py cut --out Dataset/processed/clips
Then score the clips with an independent model:
  python -I Code/eval/biolingual.py --dir Dataset/processed/clips --out Dataset/processed/clips/biolingual.csv
Stage 2 `captions`: filter contaminated clips, write score-style captions and train/val/test JSON
in the TangoFlux format [{"captions", "location", "duration"}], split by recording.
  python -I Code/data/build_clips.py captions --clips Dataset/processed/clips --out Dataset/processed/tf_data

Captions are "score" tags derived from the audio itself, e.g.
  roe deer | alarm bark | count: 3 | interval: 2.5 s | call length: 0.4 s | distance: near | background: birdsong
ND-licensed recordings are skipped (no derivatives allowed).
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code" / "analysis"))
from segment_calls import segment  # noqa: E402

OUT_SR = 44100
SPECIES = {
    # name: raw dir, detection band, thresholds, bout gap, call-family rule on median call duration (s)
    "roe deer": dict(dir="capreolus_capreolus", fmin=300, fmax=6000, thr_db=12, min_dur=0.08, merge_gap=0.08,
                     bout_gap=4.0, family=lambda d: "alarm bark" if d < 0.9 else None),
    "red deer": dict(dir="cervus_elaphus", fmin=150, fmax=4000, thr_db=12, min_dur=0.10, merge_gap=0.15,
                     bout_gap=4.0, family=lambda d: "alarm bark" if d < 0.8 else "roar"),
    "grey wolf": dict(dir="canis_lupus", fmin=150, fmax=3000, thr_db=10, min_dur=0.15, merge_gap=0.30,
                      bout_gap=6.0, family=lambda d: "howl" if d >= 1.0 else "bark"),
    # scalability test: airport / bird-strike species (adding a taxon = one line each + BioLingual labels)
    "canada goose": dict(dir="branta_canadensis", fmin=250, fmax=3000, thr_db=10, min_dur=0.06, merge_gap=0.05,
                         bout_gap=3.0, family=lambda d: "honk" if d < 0.8 else None),
    "jackdaw": dict(dir="coloeus_monedula", fmin=800, fmax=6000, thr_db=10, min_dur=0.04, merge_gap=0.04,
                    bout_gap=3.0, family=lambda d: "chak call" if d < 0.5 else None),
    "hooded crow": dict(dir="corvus_cornix", fmin=400, fmax=4000, thr_db=10, min_dur=0.08, merge_gap=0.06,
                        bout_gap=3.0, family=lambda d: "caw" if d < 1.0 else None),
}
BIRDS = {"canada goose", "jackdaw", "hooded crow"}


def windows_for(events: list[dict], total: float, max_len: float, min_len: float, pad: float, bout_gap: float):
    """Group events into bouts, then into windows no longer than max_len."""
    wins, cur = [], []
    for ev in events:
        if cur and (ev["start"] - cur[-1]["end"] > bout_gap or ev["end"] + pad - (cur[0]["start"] - pad) > max_len):
            wins.append(cur)
            cur = []
        cur.append(ev)
    if cur:
        wins.append(cur)
    out = []
    for w in wins:
        s, e = max(0.0, w[0]["start"] - pad), min(total, w[-1]["end"] + pad)
        if e - s < min_len:  # widen symmetrically inside the file
            extra = (min_len - (e - s)) / 2
            s, e = max(0.0, s - extra), min(total, e + extra)
        if e - s >= min_len * 0.75:
            out.append((s, e, w))
    return out


def cut(a) -> None:
    out = Path(a.out)
    rows = []
    for sp, cfg in SPECIES.items():
        if a.species and sp not in a.species:
            continue
        raw = ROOT / "Dataset" / "raw" / "inat_api" / cfg["dir"]
        meta = pd.read_csv(raw / "metadata.csv", dtype=str).fillna("")
        meta = meta[~meta["license"].str.contains("nd")]
        sp_dir = out / sp.replace(" ", "_")
        sp_dir.mkdir(parents=True, exist_ok=True)
        n_files = 0
        for _, m in meta.iterrows():
            wav = raw / (m["wav"] or "")
            if not m["wav"] or not wav.exists():
                continue
            y, sr = librosa.load(wav, sr=None, mono=True)
            if len(y) < sr * 1.0:
                continue
            ev, snr, _ = segment(y, sr, cfg["fmin"], cfg["fmax"], cfg["thr_db"], cfg["min_dur"], cfg["merge_gap"])
            if not ev:
                continue
            n_files += 1
            for k, (s, e, w) in enumerate(windows_for(ev, len(y) / sr, a.max_len, a.min_len, 0.6, cfg["bout_gap"])):
                if k >= a.max_per_file:
                    break
                durs = [x["dur"] for x in w]
                fam = cfg["family"](float(np.median(durs)))
                if fam is None:
                    continue
                seg = y[int(s * sr): int(e * sr)]
                seg = librosa.resample(seg, orig_sr=sr, target_sr=OUT_SR) if sr != OUT_SR else seg
                seg = seg / (np.abs(seg).max() + 1e-9) * 10 ** (-1 / 20)
                name = f"{m['obs_id']}_{m['sound_id']}_{k}.wav"
                sf.write(sp_dir / name, seg, OUT_SR, subtype="PCM_16")
                starts = np.array([x["start"] for x in w])
                ici = np.diff(starts)
                rows.append({
                    "clip": f"{sp_dir.name}/{name}", "species": sp, "call": fam, "count": len(w),
                    "interval_s": float(np.median(ici)) if len(ici) else np.nan,
                    "call_dur_s": float(np.median(durs)), "peak_hz": float(np.median([x["peak_hz"] for x in w])),
                    "level_db": float(max(x["level_db"] for x in w)), "file_snr_db": snr, "dur_s": len(seg) / OUT_SR,
                    "obs_id": m["obs_id"], "sound_id": m["sound_id"], "license": m["license"],
                    "attribution": m["attribution"], "obs_url": m["obs_url"], "src_start_s": s,
                })
        print(f"{sp}: {n_files} files with calls, {sum(r['species'] == sp for r in rows)} clips so far")
    df = pd.DataFrame(rows)
    df.to_csv(out / "clips.csv", index=False)
    print(df.groupby(["species", "call"]).agg(clips=("clip", "size"), minutes=("dur_s", lambda x: x.sum() / 60),
                                             med_count=("count", "median")).round(1))


def split_of(obs_id: str) -> str:
    h = int(hashlib.md5(obs_id.encode()).hexdigest(), 16) % 100
    return "train" if h < 85 else ("val" if h < 95 else "test")


def background(r) -> str:
    bird_p = 0 if r.get("species") in BIRDS else r.get("p_birdsong", 0)  # for birds, "birdsong" is the target itself
    best = max(("birdsong", bird_p), ("wind", r.get("p_wind", 0)), ("rain", r.get("p_rain", 0)),
               ("insects", r.get("p_insects", 0)), ("traffic", r.get("p_traffic", 0)), key=lambda t: t[1])
    return best[0] if best[1] >= 0.2 else "quiet"


def caption(r, level: str = "full") -> str:
    if level == "empty":
        return ""
    if level == "species":
        return r["species"]
    if level == "call":
        return f"{r['species']} | {r['call']}"
    parts = [r["species"], r["call"], f"count: {int(r['count'])}"]
    if r["count"] > 1 and not np.isnan(r["interval_s"]):
        parts.append(f"interval: {round(r['interval_s'] * 2) / 2:.1f} s")
    parts += [f"call length: {r['call_dur_s']:.1f} s", f"distance: {r['distance']}", f"background: {r['background']}"]
    return " | ".join(parts)


def captions(a) -> None:
    clips_dir = Path(a.clips)
    df = pd.read_csv(clips_dir / "clips.csv", dtype={"obs_id": str, "sound_id": str})
    sc = pd.read_csv(a.scores or clips_dir / "biolingual.csv")
    df = df.merge(sc.drop(columns=["species", "target_p", "target_top1_animal"], errors="ignore"),
                  left_on="clip", right_on="file", how="left")
    sys.path.insert(0, str(ROOT / "Code" / "eval"))
    from biolingual import TARGETS  # noqa: E402

    df["target_p"] = df.apply(lambda r: sum(r.get(f"p_{k}", 0) for k in TARGETS[r["species"]]), axis=1)
    n0 = len(df)
    keep = (df["target_p"] >= a.min_target_p) & (df["p_birdsong"] <= a.max_bird_p)
    print(f"contamination filter keeps {keep.sum()}/{n0} clips")
    print(df.assign(keep=keep).groupby("species")["keep"].agg(["sum", "size"]))
    df = df[keep].copy()
    # distance from detection level (dB above the file's noise floor), terciles per species
    df["distance"] = "medium"
    for sp, g in df.groupby("species"):
        lo, hi = g["level_db"].quantile([1 / 3, 2 / 3])
        df.loc[g.index[g["level_db"] <= lo], "distance"] = "far"
        df.loc[g.index[g["level_db"] >= hi], "distance"] = "near"
    df["background"] = df.apply(background, axis=1)
    df["split"] = df["obs_id"].map(split_of)
    df["caption"] = df.apply(caption, axis=1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    clip_root = Path(a.location_prefix) if a.location_prefix else clips_dir
    for split in ("train", "val", "test"):
        g = df[df["split"] == split]
        items = []
        for _, r in g.iterrows():
            loc = str(clip_root / r["clip"])
            items.append({"captions": r["caption"], "location": loc, "duration": round(float(r["dur_s"]), 3)})
            if split == "train":  # BeVo-style caption granularity mix (~10% / 5% / 5% extra copies)
                u = rng.random()
                lvl = "call" if u < 0.10 else ("species" if u < 0.15 else ("empty" if u < 0.20 else None))
                if lvl:
                    items.append({"captions": caption(r, lvl), "location": loc, "duration": round(float(r["dur_s"]), 3)})
        rng.shuffle(items)
        pd.Series(items).to_json(out / f"{split}.json", orient="values", indent=0)
        print(f"{split}: {len(g)} clips, {len(items)} entries, {g['dur_s'].sum() / 60:.1f} min")
    df.to_csv(out / "clips_captioned.csv", index=False)
    print(df.sample(min(8, len(df)), random_state=0)["caption"].to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut")
    c.add_argument("--out", default=str(ROOT / "Dataset" / "processed" / "clips"))
    c.add_argument("--species", nargs="*", default=None)
    c.add_argument("--max-len", type=float, default=10.0)
    c.add_argument("--min-len", type=float, default=3.0)
    c.add_argument("--max-per-file", type=int, default=6)
    k = sub.add_parser("captions")
    k.add_argument("--clips", default=str(ROOT / "Dataset" / "processed" / "clips"))
    k.add_argument("--scores", default=None)
    k.add_argument("--out", default=str(ROOT / "Dataset" / "processed" / "tf_data"))
    k.add_argument("--min-target-p", type=float, default=0.15)
    k.add_argument("--max-bird-p", type=float, default=0.6)
    k.add_argument("--location-prefix", default=None, help="clip root as seen on the training machine")
    a = ap.parse_args()
    cut(a) if a.cmd == "cut" else captions(a)


if __name__ == "__main__":
    main()
