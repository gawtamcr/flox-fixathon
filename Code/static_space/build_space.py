"""Build the static HF Space (jury prototype page) into Dataset/processed/static_space/.

Run from repo root:  .venv/bin/python -I <this file>
Reads only; writes only into the build folder.
"""
import csv, html, json, os, re, shutil
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from PIL import Image

ROOT = "/Users/gawtamcr/Desktop/Hackathon/Fixathon"
P = os.path.join(ROOT, "Dataset/processed")
OUT = os.path.join(P, "static_space")
AUD = os.path.join(OUT, "audio")
IMG = os.path.join(OUT, "img")
SR = 22050

if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(AUD); os.makedirs(IMG)

esc = html.escape


def prep(src, dst):
    """mono, trim trailing digital silence (|x| < 1e-3), resample to 22.05 kHz, 16-bit WAV."""
    y, sr = sf.read(src, always_2d=True, dtype="float32")
    y = y.mean(axis=1)
    nz = np.flatnonzero(np.abs(y) >= 1e-3)
    if len(nz):
        y = y[: nz[-1] + 1]
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    pk = float(np.abs(y).max()) if len(y) else 0.0
    if pk > 0.999:  # guard only against clipping; levels are otherwise untouched
        y = y / pk * 0.999
    sf.write(dst, y, SR, subtype="PCM_16")
    return len(y) / SR


def load_set(d):
    m = pd.read_csv(os.path.join(d, "manifest.csv"))
    b = pd.read_csv(os.path.join(d, "biolingual.csv"))
    c = pd.read_csv(os.path.join(d, "controllability.csv"))
    df = m.merge(b[["file", "top1", "top1_animal", "target_p", "p_dog_bark"]], on="file")
    df = df.merge(c[["file", "det_count"]], on="file")
    return df


LABEL = {"roe_deer": "roe deer", "red_deer_bark": "red deer bark", "red_deer_roar": "red deer roar",
         "wolf_howl": "wolf howl", "wolf_growl": "wolf growl", "dog_bark": "dog bark", "insects": "insects",
         "birdsong": "birdsong", "human": "human", "wind": "wind", "rain": "rain", "traffic": "traffic"}
SPECIES_WORD = {"roe deer": "roe deer", "grey wolf": "grey wolf", "red deer": "red deer"}

used = []  # rows for clips.csv


def req_count(prompt):
    m = re.search(r"count:\s*(\d+)", prompt)
    return int(m.group(1)) if m else None


def synth_entry(row, src_dir, model_label):
    fn = row["file"]
    assert fn.startswith("SYNTHETIC_")
    dur = prep(os.path.join(src_dir, fn), os.path.join(AUD, fn))
    used.append(dict(file="audio/" + fn, kind="SYNTHETIC (AI-generated)", species=row["species"],
                     prompt=row["prompt"], seed=int(row["seed"]), model=model_label,
                     requested_count=req_count(row["prompt"]) or "", detected_count=int(row["det_count"]),
                     biolingual_species_p=round(float(row["target_p"]), 3),
                     biolingual_top_label=row["top1"], license="", attribution="", source_url="",
                     duration_s=round(dur, 2)))
    return fn, dur


def heard_html(row):
    sp = SPECIES_WORD[row["species"]]
    p = float(row["target_p"])
    s = f'BioLingual: <b>{esc(sp)}</b> p&nbsp;=&nbsp;{p:.2f}'
    top = row["top1"]
    top_is_target = (row["species"] == "roe deer" and top == "roe_deer") or \
                    (row["species"] == "grey wolf" and top in ("wolf_howl", "wolf_growl")) or \
                    (row["species"] == "red deer" and top in ("red_deer_bark", "red_deer_roar"))
    if not top_is_target:
        s += f' · top label: {esc(LABEL.get(top, top))}'
    return s


def player(fn, kind):
    return (f'<audio controls preload="metadata" src="audio/{esc(fn)}">'
            f'<a href="audio/{esc(fn)}">download {esc(kind)} clip</a></audio>')


SYN_BADGE = '<span class="badge synth" title="AI-generated audio, not a recording of an animal">SYNTHETIC</span>'
REAL_BADGE = '<span class="badge real" title="Field recording from iNaturalist">REAL RECORDING</span>'

# ---------------------------------------------------------------- gallery (pack_v1, final model)
pack_dir = os.path.join(P, "pack_v1")
pack = load_set(pack_dir)
GALLERY = [
    ("rd1", "Roe deer · 1 alarm bark"),
    ("rd3", "Roe deer · 3 alarm barks"),
    ("rd5", "Roe deer · 5 alarm barks"),
    ("wh2", "Grey wolf · 2 howls"),
    ("wb3", "Grey wolf · 3 barks"),
    ("ddr", "Red deer · roar"),
]
NOTES = {
    "wb3": "Only 1 of the 6 wolf-bark seeds was recognised as wolf by BioLingual. Its label set has wolf howl and "
           "growl but no wolf-bark class, so this is a weak point and a weak test at the same time.",
    "ddr": "Red deer is our weakest species: 75 training clips against 780 for roe deer. Many red deer "
           "alarm-bark prompts are heard as roe deer.",
    "wh2": "The energy detector is unreliable for long howls, so treat wolf counts as approximate.",
}
gallery_html = []
gallery_log = []
for pid, title in GALLERY:
    g = pack[pack.id == pid].copy()
    n_all = len(g)
    g = g.sort_values(["target_p", "seed"], ascending=[False, True]).head(3).sort_values("seed")
    prompt = g.prompt.iloc[0]
    rc = req_count(prompt)
    cells = []
    for _, r in g.iterrows():
        fn, dur = synth_entry(r, pack_dir, "TangoFlux fine-tuned (ft1 epoch 10)")
        det = int(r["det_count"])
        cells.append(f'''
        <div class="variant">
          <div class="vhead">{SYN_BADGE}<span class="seed">seed {int(r["seed"])}</span></div>
          {player(fn, "SYNTHETIC")}
          <div class="meta"><span class="count">detected calls: <b>{det}</b></span>
          <span class="heard">{heard_html(r)}</span></div>
        </div>''')
        gallery_log.append((pid, fn, int(r["seed"]), rc, det, round(float(r["target_p"]), 2)))
    note = f'<p class="note">{esc(NOTES[pid])}</p>' if pid in NOTES else ""
    gallery_html.append(f'''
    <article class="card prompt-card">
      <header class="pc-head">
        <h3>{esc(title)}</h3>
        <span class="req">requested calls: <b>{rc if rc is not None else "n/a"}</b></span>
      </header>
      <code class="prompt">{esc(prompt)}</code>
      <div class="variants">{"".join(cells)}</div>
      <p class="sel">3 of {n_all} seeds shown: the ones BioLingual rated most likely to be the requested species.</p>
      {note}
    </article>''')

# ---------------------------------------------------------------- before / after (matched request, seed 0)
v0_dir, v1_dir = os.path.join(P, "ctrl_v0s"), os.path.join(P, "ctrl_v1e10s")
v0, v1 = load_set(v0_dir), load_set(v1_dir)
BA = ["rc2_2_far", "rc3_2_far"]


def ba_cell(df, d, pid, model_label, zero):
    r = df[(df.id == pid) & (df.seed == 0)].iloc[0]
    fn, dur = synth_entry(r, d, model_label)
    if zero:
        heard = f'BioLingual top label: <b>dog bark</b> p&nbsp;=&nbsp;{float(r["p_dog_bark"]):.2f} · roe deer p&nbsp;=&nbsp;{float(r["target_p"]):.2f}'
    else:
        heard = heard_html(r)
    return f'''
      <div class="variant">
        <div class="vhead">{SYN_BADGE}<span class="seed">seed 0</span></div>
        <code class="prompt small">{esc(r["prompt"])}</code>
        {player(fn, "SYNTHETIC")}
        <div class="meta"><span class="count">requested {req_count(r["prompt"]) or int(r["count"])} · detected calls: <b>{int(r["det_count"])}</b></span>
        <span class="heard">{heard}</span></div>
      </div>''', r


zero_cells, ft_cells, ba_log = [], [], []
for pid in BA:
    h0, r0 = ba_cell(v0, v0_dir, pid, "TangoFlux zero-shot (declare-lab/TangoFlux)", True)
    h1, r1 = ba_cell(v1, v1_dir, pid, "TangoFlux fine-tuned (ft1 epoch 10)", False)
    zero_cells.append(h0); ft_cells.append(h1)
    ba_log += [("zero-shot", r0["file"], round(float(r0["p_dog_bark"]), 2)), ("fine-tuned", r1["file"], round(float(r1["target_p"]), 2))]

# ---------------------------------------------------------------- real reference recordings
cap = pd.read_csv(os.path.join(P, "tf_data/clips_captioned.csv"))
REAL = {
    "roe deer": ["roe_deer/319334877_1660398_4.wav", "roe_deer/374389357_2037334_1.wav", "roe_deer/279305033_1447126_1.wav"],
    "grey wolf": ["grey_wolf/336053702_1749818_2.wav", "grey_wolf/229491499_1132957_1.wav"],
    "red deer": ["red_deer/407995350_2195069_1.wav", "red_deer/33496482_47668_0.wav"],
}
LIC = {"cc0": ("CC0", "https://creativecommons.org/publicdomain/zero/1.0/"),
       "cc-by": ("CC BY", "https://creativecommons.org/licenses/by/4.0/"),
       "cc-by-nc": ("CC BY-NC", "https://creativecommons.org/licenses/by-nc/4.0/")}


def real_cell(clip):
    r = cap[cap["clip"] == clip].iloc[0]
    assert r["split"] in ("val", "test"), clip
    assert r["license"] in ("cc0", "cc-by", "cc-by-nc"), clip
    sp_slug = r["species"].replace(" ", "-")
    fn = f'REAL_{sp_slug}_{r["call"].replace(" ", "-")}_inat-{os.path.basename(clip)}'
    dur = prep(os.path.join(P, "clips", clip), os.path.join(AUD, fn))
    url = str(r["obs_url"]).replace("http://", "https://")
    lic_name, lic_url = LIC[r["license"]]
    if r["license"] == "cc0":
        who = "iNaturalist user, no rights reserved"
    else:
        who = re.sub(r",\s*some rights reserved.*$", "", str(r["attribution"])).strip()
    used.append(dict(file="audio/" + fn, kind="REAL field recording (excerpt)", species=r["species"],
                     prompt="", seed="", model="", requested_count="", detected_count=int(r["count"]),
                     biolingual_species_p=round(float(r["target_p"]), 3), biolingual_top_label=r["top1"],
                     license=lic_name, attribution=who, source_url=url, duration_s=round(dur, 2)))
    return f'''
      <div class="variant real-v">
        <div class="vhead">{REAL_BADGE}<span class="seed">{esc(r["species"])} · {esc(r["call"])}</span></div>
        {player(fn, "REAL")}
        <div class="meta"><span class="attr">{esc(who)} · <a href="{esc(lic_url)}" rel="license noopener" target="_blank">{esc(lic_name)}</a> ·
        <a href="{esc(url)}" target="_blank" rel="noopener">iNaturalist obs. {int(r["obs_id"])}</a></span>
        <span class="heard">held-out {esc(r["split"])} split, never used for training</span></div>
      </div>''', (r["species"], fn, who, lic_name, url)


real_html, real_log = {}, []
for sp, clips in REAL.items():
    cells = []
    for c in clips:
        h, info = real_cell(c)
        cells.append(h); real_log.append(info)
    real_html[sp] = "".join(cells)

# ---------------------------------------------------------------- real ambience (pack_v1 vs pack_v1_amb, same clip)
amb_dir = os.path.join(P, "pack_v1_amb")
amb = pd.read_csv(os.path.join(amb_dir, "manifest.csv")).merge(
    pd.read_csv(os.path.join(amb_dir, "biolingual.csv"))[["file", "top1", "target_p"]], on="file")
AMB = [("rd3", "Roe deer · 3 alarm barks"), ("rd5f", "Roe deer · 5 alarm barks, far"), ("wh2", "Grey wolf · 2 howls")]
ambient_html = []
for pid, title in AMB:
    a_ = amb[amb.id == pid].sort_values("target_p", ascending=False).iloc[0]
    c_ = pack[pack.file == a_["source_file"]].iloc[0]
    fn0, _ = synth_entry(c_, pack_dir, "TangoFlux fine-tuned (ft1 epoch 10)")
    fn1 = a_["file"]
    dur = prep(os.path.join(amb_dir, fn1), os.path.join(AUD, fn1))
    used.append(dict(file="audio/" + fn1, kind="SYNTHETIC call + REAL field ambience", species=a_["species"],
                     prompt=a_["prompt"], seed=int(a_["seed"]), model="fine-tuned + real ambience",
                     requested_count=req_count(a_["prompt"]) or "", detected_count="",
                     biolingual_species_p=round(float(a_["target_p"]), 3), biolingual_top_label=a_["top1"],
                     license=a_["amb_license"], attribution="ambience: " + str(a_["amb_attribution"]),
                     source_url=a_["amb_obs_url"], duration_s=round(dur, 2)))
    who = re.sub(r",\s*some rights reserved.*$", "", str(a_["amb_attribution"])).strip()
    ambient_html.append(f"""
    <article class="card prompt-card">
      <header class="pc-head"><h3>{esc(title)}</h3><span class="req">seed {int(a_["seed"])}</span></header>
      <code class="prompt">{esc(a_["prompt"])}</code>
      <div class="variants two">
        <div class="variant"><div class="vhead">{SYN_BADGE}<span class="seed">as generated</span></div>
          {player(fn0, "SYNTHETIC")}
          <div class="meta"><span class="heard">{heard_html(c_)}</span></div></div>
        <div class="variant"><div class="vhead">{SYN_BADGE}<span class="seed">+ real field ambience</span></div>
          {player(fn1, "SYNTHETIC")}
          <div class="meta"><span class="heard">BioLingual: <b>{esc(a_["species"])}</b> p&nbsp;=&nbsp;{float(a_["target_p"]):.2f}</span>
          <span class="attr">ambience: {esc(who)} · {esc(str(a_["amb_license"]).upper())} ·
          <a href="{esc(str(a_["amb_obs_url"]).replace("http://", "https://"))}" target="_blank" rel="noopener">iNaturalist</a></span></div></div>
      </div>
    </article>""")

# ---------------------------------------------------------------- birds (scalability test), only once results exist
BR = os.path.join(P, "birds_results")
birds_html = '<p class="lead">Results pending: three airport / bird-strike species are being added end to end right now.</p>'
if os.path.exists(os.path.join(BR, "page.json")):
    info = json.load(open(os.path.join(BR, "page.json")))
    cells = []
    zs_dir, ft_dir = os.path.join(BR, "ctrl_birds_zs"), os.path.join(BR, info.get("ft_dir", "ctrl_birds6"))

    def bird_cell(d, r, lab, sp, count):
        prep(os.path.join(d, r["file"]), os.path.join(AUD, r["file"]))
        used.append(dict(file="audio/" + r["file"], kind="SYNTHETIC (AI-generated)", species=sp, prompt=r["prompt"],
                         seed=int(r["seed"]), model=lab, requested_count=count, detected_count=r["det_count"],
                         biolingual_species_p=round(r["target_p"], 3), biolingual_top_label=r["top1"], license="",
                         attribution="", source_url="", duration_s=""))
        heard = f'{esc(sp)} p&nbsp;=&nbsp;{r["target_p"]:.2f}' + ("" if r["ok"] else f' · top: {esc(r["top1"].replace("_", " "))}')
        return (f'<td title="prompt: {esc(r["prompt"])}">{player(r["file"], "SYNTHETIC")}'
                f'<div class="bm">detected {r["det_count"]} · {heard}</div></td>')

    for b in info["examples"]:
        trs = "".join(f'<tr><td class="rq">{esc(x["request"])}</td>'
                      f'{bird_cell(zs_dir, x["zs"], "zero-shot TangoFlux", b["species"], x["count"])}'
                      f'{bird_cell(ft_dir, x["ft"], "our 6-species model (epoch 3)", b["species"], x["count"])}</tr>'
                      for x in b["rows"])
        rr = b["real"]
        dur = prep(os.path.join(BR, "real", rr["file"]), os.path.join(AUD, rr["out"]))
        used.append(dict(file="audio/" + rr["out"], kind="REAL field recording (excerpt)", species=b["species"], prompt="",
                         seed="", model="", requested_count="", detected_count=rr["count"], biolingual_species_p="",
                         biolingual_top_label="", license=rr["license"], attribution=rr["who"], source_url=rr["url"],
                         duration_s=round(dur, 2)))
        real_html_b = (f'<div class="variant real-v"><div class="vhead">{REAL_BADGE}<span class="seed">{esc(b["species"])} · {esc(rr["call"])}</span></div>'
                       f'{player(rr["out"], "REAL")}<div class="meta"><span class="attr">{esc(rr["who"])} · {esc(rr["license"].upper())} · '
                       f'<a href="{esc(rr["url"])}" target="_blank" rel="noopener">iNaturalist</a></span>'
                       f'<span class="heard">held-out recording, never used for training</span></div></div>')
        cells.append(f'<article class="card prompt-card"><header class="pc-head"><h3>{esc(b["title"])}</h3>'
                     f'<span class="req">{SYN_BADGE} seed 0, not cherry-picked</span></header>'
                     f'<div class="table-wrap"><table class="btab"><thead><tr><th>Request</th><th>Zero-shot TangoFlux</th>'
                     f'<th>Our 6-species model</th></tr></thead><tbody>{trs}</tbody></table></div>'
                     f'<p class="sel">Reference:</p>{real_html_b}</article>')
    birds_html = info["intro_html"] + "".join(cells) + info["table_html"]
    for f in info.get("figs", []):
        shutil.copy(os.path.join(BR, f), os.path.join(IMG, f))

# ---------------------------------------------------------------- images
for f in ["ctrl_v0s.png", "ctrl_v1e10s.png", "acoustics_real_vs_gen.png", "ctrl_birds_zs.png", "ctrl_birds6e3.png",
          "listening_test_qr.png", "listening_test_v2.png"]:
    shutil.copy(os.path.join(ROOT, "Files/figures", f), os.path.join(IMG, f))
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture.svg"), os.path.join(IMG, "architecture.svg"))
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture_detailed.svg"), os.path.join(IMG, "architecture_detailed.svg"))
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.html"), os.path.join(OUT, "test.html"))  # short https link to the listening test
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compose.js"), os.path.join(OUT, "compose.js"))
shutil.copytree(os.path.join(P, "compose_assets"), os.path.join(OUT, "compose"))  # Tap-to-compose grains + beds (make_grains.py)
im = Image.open(os.path.join(ROOT, "Files/figures/title_spectrogram_synthetic.png")).convert("RGB")
w, h = im.size
im = im.resize((1600, round(h * 1600 / w)), Image.LANCZOS)
im.save(os.path.join(IMG, "hero_spectrogram_SYNTHETIC.jpg"), quality=82, optimize=True, progressive=True)

# ---------------------------------------------------------------- static JSON API (api/v1, CORS-open via HF)
import runpy
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_api.py"), run_name="__main__")

# ---------------------------------------------------------------- clips.csv
with open(os.path.join(OUT, "clips.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(used[0].keys()))
    wr.writeheader(); wr.writerows(used)

# ---------------------------------------------------------------- page
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index_template.html")).read()
page = (tpl.replace("{{GALLERY}}", "".join(gallery_html))
           .replace("{{ZERO}}", "".join(zero_cells))
           .replace("{{FT}}", "".join(ft_cells))
           .replace("{{REAL_ROE}}", real_html["roe deer"])
           .replace("{{REAL_WOLF}}", real_html["grey wolf"])
           .replace("{{REAL_RED}}", real_html["red deer"])
           .replace("{{AMBIENT}}", "".join(ambient_html))
           .replace("{{BIRDS}}", birds_html))
assert "{{" not in page
open(os.path.join(OUT, "index.html"), "w").write(page)
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README_space.md"), os.path.join(OUT, "README.md"))

# ---------------------------------------------------------------- report
print("GALLERY"); [print("  ", x) for x in gallery_log]
print("BEFORE/AFTER"); [print("  ", x) for x in ba_log]
print("REAL"); [print("  ", x) for x in real_log]
tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
print("files:", sum(len(fs) for _, _, fs in os.walk(OUT)), "total MB:", round(tot / 1e6, 2))
