#!/usr/bin/env python3
"""Build a local HTML review page: prompts → generated variants, real vs generated, scores, spectrograms.

  python -I Code/review/make_review.py            # then: open Dataset/processed/review/index.html

Reads whatever exists among Dataset/processed/{pack_v0,pack_v1,ctrl_v0,ctrl_v1} (manifest.csv,
biolingual.csv, controllability.csv) and real clips from Dataset/processed/tf_data/clips_captioned.csv.
Audio is referenced by relative path (nothing is copied); spectrogram PNGs go to review/spec/.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "Dataset" / "processed"
OUT = P / "review"
SETS = [("pack_v0", "Pack v0: zero-shot TangoFlux (natural-language prompts)"),
        ("pack_v1", "Pack v1: fine-tuned TangoFlux"),
        ("ctrl_v0", "Controllability grid: zero-shot (natural-language prompts)"),
        ("ctrl_v1e10", "Controllability grid: fine-tuned, epoch 10 checkpoint (score-tag prompts)"),
        ("pack_v1e10_deer", "Early deer pack: fine-tuned, epoch 10 (roe + red deer, score-tag prompts)"),
        ("ctrl_v1", "Controllability grid: fine-tuned (score-tag prompts)")]
CALLS = [("grey wolf", "howl"), ("grey wolf", "bark"), ("roe deer", "alarm bark"), ("red deer", "alarm bark"), ("red deer", "roar")]
LABEL = {"wolf_howl": "wolf howl", "wolf_growl": "wolf growl", "dog_bark": "dog bark", "roe_deer": "roe deer",
         "red_deer_bark": "red deer bark", "red_deer_roar": "red deer roar", "birdsong": "birdsong", "human": "human",
         "wind": "wind", "rain": "rain", "traffic": "traffic", "insects": "insects"}


def spec_png(wav: Path, png: Path) -> None:
    if png.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y, sr = librosa.load(wav, sr=22050, mono=True, duration=12)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=256)), ref=np.max)
    fig = plt.figure(figsize=(3.6, 1.0), dpi=80)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(S[:372], origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)  # 0-8 kHz
    ax.axis("off")
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    plt.close(fig)


def card(wav: Path, title: str, sub: str, cls: str) -> str:
    png = OUT / "spec" / (wav.parent.name + "__" + wav.stem + ".png")
    spec_png(wav, png)
    rel_wav = Path("..") / wav.relative_to(P)
    return (f'<div class="card {cls}"><div class="tag">{html.escape(title)}</div>'
            f'<img src="spec/{png.name}" loading="lazy"><audio controls preload="none" src="{html.escape(str(rel_wav))}"></audio>'
            f'<div class="sub">{sub}</div></div>')


def gen_section(name: str, title: str) -> str:
    d = P / name
    if not (d / "manifest.csv").exists():
        return ""
    m = pd.read_csv(d / "manifest.csv")
    if (d / "biolingual.csv").exists():
        m = m.merge(pd.read_csv(d / "biolingual.csv")[["file", "top1_animal", "top1", "target_p"]], on="file", how="left")
    if (d / "controllability.csv").exists():
        m = m.merge(pd.read_csv(d / "controllability.csv")[["file", "det_count", "det_interval"]], on="file", how="left")
    parts = [f'<h2 id="{name}">{html.escape(title)}</h2>']
    if "target_p" in m:
        s = m.groupby("species")["target_p"].apply(lambda x: (x >= 0.5).mean())
        parts.append("<p class='note'>Independent check (BioLingual zero-shot): share of clips heard as the requested species: "
                     + ", ".join(f"<b>{html.escape(k)}</b> {v:.0%}" for k, v in s.items()) + "</p>")
    for pid, g in m.groupby("id", sort=False):
        r0 = g.iloc[0]
        req = []
        for k in ("count", "interval", "distance"):
            if k in g and pd.notna(r0.get(k)) and str(r0.get(k)) != "":
                req.append(f"{k}={r0[k]}")
        parts.append(f'<div class="prompt"><div class="ptext"><code>{html.escape(pid)}</code> {html.escape(str(r0["prompt"]))}'
                     f' <span class="req">{html.escape(" · ".join(req))}</span></div><div class="row">')
        for _, r in g.iterrows():
            sub = []
            if pd.notna(r.get("top1")):
                ok = (r.get("target_p") or 0) >= 0.5
                sub.append(f'BioLingual hears: <b class="{"ok" if ok else "bad"}">{LABEL.get(r["top1"], r["top1"])}</b>')
            if pd.notna(r.get("det_count")):
                sub.append(f"detected calls: <b>{int(r['det_count'])}</b>")
            parts.append(card(d / r["file"], f"SYNTHETIC · seed {r['seed']}", " · ".join(sub), "syn"))
        parts.append("</div></div>")
    for fig in sorted(d.glob("*.png")):
        rel = Path("..") / fig.relative_to(P)
        parts.append(f'<img class="fig" src="{html.escape(str(rel))}">')
    return "\n".join(parts)


def real_vs_gen() -> str:
    capf = P / "tf_data" / "clips_captioned.csv"
    if not capf.exists():
        return ""
    cap = pd.read_csv(capf)
    gens = []
    for name, _ in SETS:
        d = P / name
        if (d / "manifest.csv").exists() and (d / "biolingual.csv").exists():
            m = pd.read_csv(d / "manifest.csv").merge(pd.read_csv(d / "biolingual.csv")[["file", "top1", "target_p"]], on="file")
            m["dir"] = d
            m["set"] = name
            gens.append(m)
    gen = pd.concat(gens) if gens else pd.DataFrame()
    parts = ['<h2 id="realgen">Real recordings vs generated</h2><p class="note">Real = held-out iNaturalist clips (never used for training), '
             'with attribution. Generated = best-scoring variants per set. Spectrograms 0–8 kHz.</p>']
    for sp, call in CALLS:
        rc = cap[(cap["species"] == sp) & (cap["call"] == call) & cap["split"].isin(["val", "test"])].head(4)
        if rc.empty:
            continue
        parts.append(f'<h3>{html.escape(sp)} · {html.escape(call)}</h3><div class="row">')
        for _, r in rc.iterrows():
            att = f'{html.escape(str(r["attribution"]))} ({html.escape(str(r["license"]))}) <a href="{html.escape(str(r["obs_url"]))}" target="_blank">obs</a>'
            parts.append(card(P / "clips" / r["clip"], "REAL recording", f'<i>{html.escape(str(r["caption"]))}</i><br>{att}', "real"))
        parts.append("</div>")
        if not gen.empty:
            gcall = call.replace(" ", "-")
            for setname, gg in gen[(gen["species"] == sp) & (gen["call"] == gcall)].groupby("set"):
                top = gg.sort_values("target_p", ascending=False).head(4)
                parts.append(f'<div class="row">')
                for _, r in top.iterrows():
                    parts.append(card(Path(r["dir"]) / r["file"], f"SYNTHETIC · {setname}",
                                      f'<i>{html.escape(str(r["prompt"]))}</i><br>BioLingual: {LABEL.get(r["top1"], r["top1"])}', "syn"))
                parts.append("</div>")
    return "\n".join(parts)


def training() -> str:
    log = P / "ft1.log"
    if not log.exists():
        return ""
    rows = [l.split("Epoch: ")[1].strip() for l in log.read_text(errors="ignore").splitlines() if "Epoch: " in l and "Loss Train" in l]
    if not rows:
        return ""
    return ('<h2 id="train">Fine-tuning progress</h2><table><tr><th>epoch · train loss · val loss</th></tr>'
            + "".join(f"<tr><td>{html.escape(r)}</td></tr>" for r in rows) + "</table>")


CSS = """body{font:14px/1.45 -apple-system,system-ui,sans-serif;margin:0 auto;max-width:1400px;padding:16px;background:#fafaf7;color:#222}
h1{margin:.2em 0}h2{margin-top:2em;border-bottom:2px solid #ddd;padding-bottom:4px}.note{color:#555}
nav a{margin-right:14px}.prompt{margin:14px 0;padding:10px;background:#fff;border:1px solid #e5e5e0;border-radius:8px}
.ptext{margin-bottom:6px}.req{color:#7a5;font-size:12px;margin-left:8px}.row{display:flex;flex-wrap:wrap;gap:10px;margin:8px 0}
.card{width:290px;background:#fff;border:1px solid #ddd;border-radius:6px;padding:6px}.card img{width:100%;height:70px;object-fit:fill;border-radius:3px}
.card audio{width:100%;height:30px}.tag{font-size:11px;font-weight:700;letter-spacing:.03em}.syn .tag{color:#b04}.real .tag{color:#06a}
.syn{border-left:4px solid #b04}.real{border-left:4px solid #06a}.sub{font-size:12px;color:#444}.ok{color:#080}.bad{color:#c30}
.fig{max-width:100%;margin:10px 0;border:1px solid #ddd}table{border-collapse:collapse}td,th{padding:3px 10px;border-bottom:1px solid #eee;text-align:left}
code{background:#eee;padding:0 4px;border-radius:3px}"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    body = [gen_section(n, t) for n, t in SETS]
    nav = " ".join(f'<a href="#{n}">{n}</a>' for n, _ in SETS if (P / n / "manifest.csv").exists())
    doc = (f"<!doctype html><html><head><meta charset='utf-8'><title>Fox review</title><style>{CSS}</style></head><body>"
           f"<h1>🦊 What did the fox say? Review page</h1><p class='note'>Local review only. Red cards = <b>SYNTHETIC</b> (AI-generated), "
           f"blue cards = REAL recordings. Generated with TangoFlux (non-commercial research license).</p>"
           f"<nav>{nav} <a href='#realgen'>real vs generated</a> <a href='#train'>training</a></nav>"
           + real_vs_gen() + "\n".join(body) + training() + "</body></html>")
    (OUT / "index.html").write_text(doc)
    print(f"→ {OUT / 'index.html'}")


if __name__ == "__main__":
    sys.exit(main())
