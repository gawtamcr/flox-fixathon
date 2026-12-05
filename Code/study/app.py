"""Listening study + sample gallery (Hugging Face Space, Gradio).

Study: 10 two-alternative trials ("which one is the real recording?") + 6 single clips
(realism 1-5, "which animal?"). Anonymous: random session id, optional "expert" flag.
Responses -> JSONL in ./responses, synced to a private HF dataset (env RESULTS_REPO,
HF_TOKEN as a Space secret) with huggingface_hub.CommitScheduler.

Files expected next to app.py:
  stimuli/stimuli.csv  columns: kind,item_id,species,call,real,synthetic,model
                       kind=pair -> real + synthetic paths; kind=single -> one of them filled
  gallery/gallery.csv  columns: section,prompt,file,model   (+ gallery/*.png figures)
  ATTRIBUTION.md       credits for the real recordings
"""
from __future__ import annotations

import json
import os
import random
import time
import uuid
from pathlib import Path

import gradio as gr
import pandas as pd

HERE = Path(__file__).parent
STIM = pd.read_csv(HERE / "stimuli" / "stimuli.csv").fillna("") if (HERE / "stimuli" / "stimuli.csv").exists() else pd.DataFrame()
GAL = pd.read_csv(HERE / "gallery" / "gallery.csv").fillna("") if (HERE / "gallery" / "gallery.csv").exists() else pd.DataFrame()
N_PAIRS, N_SINGLES = 7, 0
EXPERT_OPTS = ["🌿 I work with wildlife, animals or bioacoustics (or I'm from Flox)", "🎧 General listener"]
VERSION = "v2"  # v2: 7 named pairs, background level matched inside each pair (v1 pilot: 10 pairs + 6 singles)
SLOTS = ["roe deer", "roe deer", "red deer", "grey wolf", "canada goose", "jackdaw", "hooded crow"]
NAME = {"roe deer": "Roe deer", "red deer": "Red deer", "grey wolf": "Grey wolf", "canada goose": "Canada goose",
        "jackdaw": "Jackdaw", "hooded crow": "Hooded crow"}
ANIMALS = ["Wolf", "Roe deer", "Red deer", "Dog", "Other / not sure"]

RESP_DIR = HERE / "responses"
RESP_DIR.mkdir(exist_ok=True)
RESP_FILE = RESP_DIR / f"responses_{uuid.uuid4().hex[:8]}.jsonl"
scheduler = None
if os.environ.get("RESULTS_REPO") and os.environ.get("HF_TOKEN"):
    from huggingface_hub import CommitScheduler

    scheduler = CommitScheduler(repo_id=os.environ["RESULTS_REPO"], repo_type="dataset", folder_path=RESP_DIR,
                                path_in_repo="data", every=1, private=True, token=os.environ["HF_TOKEN"])


def save(row: dict) -> None:
    line = json.dumps(row) + "\n"
    if scheduler:
        with scheduler.lock:
            RESP_FILE.open("a").write(line)
    else:
        RESP_FILE.open("a").write(line)


def p(rel: str) -> str:
    return str(HERE / "stimuli" / rel)


def new_session(expert: bool) -> dict:
    P = STIM[STIM["kind"] == "pair"]
    picks = []  # one pair per slot, drawn from that species' pool, no repeats; order shuffled
    for sp in SLOTS:
        cand = P[(P["species"] == sp) & ~P["item_id"].isin([x["item_id"] for x in picks])]
        if len(cand):
            picks.append(cand.sample(n=1).iloc[0])
    random.shuffle(picks)
    pairs = pd.DataFrame(picks)
    singles = STIM[STIM["kind"] == "single"].sample(frac=1).head(N_SINGLES)
    trials = []
    for _, r in pairs.iterrows():
        real_left = random.random() < 0.5
        trials.append({"kind": "pair", "item_id": r["item_id"], "species": r["species"], "model": r["model"],
                       "A": r["real"] if real_left else r["synthetic"], "B": r["synthetic"] if real_left else r["real"],
                       "real_is": "A" if real_left else "B"})
    for _, r in singles.iterrows():
        f = r["real"] or r["synthetic"]
        trials.append({"kind": "single", "item_id": r["item_id"], "species": r["species"], "model": r["model"],
                       "file": f, "is_real": bool(r["real"])})
    return {"sid": uuid.uuid4().hex[:12], "expert": bool(expert), "trials": trials, "i": 0, "correct": 0, "t0": time.time()}


def render(st: dict):
    """Updates for: intro, pair_box, single_box, done_box, progress, A, B, single_audio, choice, conf, realism, animal,
    feedback, next_button. Shows the current trial with answers unlocked and the feedback hidden."""
    n = len(st["trials"])
    hide_fb = gr.update(visible=False, value="")
    if st["i"] >= n:
        npairs = sum(t["kind"] == "pair" for t in st["trials"])
        msg = (f"### Thank you! 🦊\nYou picked the real recording in **{st['correct']} of {npairs}** pairs. "
               "50% would mean the AI sounds are indistinguishable from real recordings for human ears.\n\n"
               "*All AI-generated clips in this study are synthetic and are never presented as real observations.*")
        return (gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True, value=msg),
                "", None, None, None, None, None, None, None, hide_fb, gr.update(visible=False))
    t = st["trials"][st["i"]]
    prog = f"**Clip {st['i'] + 1} / {n}**"
    btn = gr.update(value="Check answer", visible=True)
    if t["kind"] == "pair":
        name = NAME.get(t["species"], t["species"])
        prog = (f"### {name}\n**Pair {st['i'] + 1} of {n}.** Both clips are a {name.lower()}: one is a real field recording, "
                f"one is AI-generated, with the same background level. Which one is the real recording?")
        return (gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False),
                prog, gr.update(value=p(t["A"]), label="A"), gr.update(value=p(t["B"]), label="B"), None,
                gr.update(value=None, interactive=True), gr.update(value=None, interactive=True), None, None, hide_fb, btn)
    return (gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False),
            prog, None, None, p(t["file"]), None, None, gr.update(value=None, interactive=True),
            gr.update(value=None, interactive=True), hide_fb, btn)


def start(expert, consent):
    if expert not in EXPERT_OPTS:
        raise gr.Error("Please choose which describes you best.")
    expert = expert == EXPERT_OPTS[0]
    if not consent:
        raise gr.Error("Please tick the consent box to start.")
    if STIM.empty:
        raise gr.Error("Stimuli not loaded yet.")
    st = new_session(expert)
    return (st, *render(st))


def answer(st, choice, conf, realism, animal):
    """First click: save the answer and reveal which clip was real (players relabelled, so people can replay both).
    Second click: next trial."""
    if st.get("revealed"):
        st["revealed"] = False
        st["i"] += 1
        return (st, *render(st))
    t = st["trials"][st["i"]]
    row = {"sid": st["sid"], "expert": st["expert"], "trial": st["i"], "kind": t["kind"], "item_id": t["item_id"],
           "species": t["species"], "model": t["model"], "ts": time.time(), "version": VERSION}
    keep = gr.update()
    last = st["i"] + 1 >= len(st["trials"])
    btn = gr.update(value="See your score" if last else "Next pair →")
    if t["kind"] == "pair":
        if choice not in ("A", "B"):
            raise gr.Error("Pick A or B.")
        ok = choice == t["real_is"]
        st["correct"] += int(ok)
        row.update({"choice": choice, "real_is": t["real_is"], "correct": ok, "confidence": conf})
        save(row)
        st["revealed"] = True
        real, fake = t["real_is"], ("B" if t["real_is"] == "A" else "A")
        name = NAME.get(t["species"], t["species"]).lower()
        msg = (f"### ✅ Correct! **{real}** was the real {name}." if ok else
               f"### ❌ Not this time: **{real}** was the real {name}, **{fake}** was AI-generated.")
        msg += f"\nReplay both to hear the difference. Score so far: **{st['correct']} / {st['i'] + 1}**"
        lab = {real: f"{real} · ✅ REAL recording", fake: f"{fake} · 🤖 AI-generated (SYNTHETIC)"}
        return (st, keep, keep, keep, keep, keep, gr.update(label=lab["A"]), gr.update(label=lab["B"]), keep,
                gr.update(interactive=False), gr.update(interactive=False), keep, keep,
                gr.update(visible=True, value=msg), btn)
    if realism is None or animal is None:
        raise gr.Error("Rate realism and pick an animal.")
    row.update({"is_real": t["is_real"], "realism": int(realism), "animal": animal})
    save(row)
    st["revealed"] = True
    msg = "### This clip was a ✅ REAL recording." if t["is_real"] else "### This clip was 🤖 AI-generated (SYNTHETIC)."
    return (st, keep, keep, keep, keep, keep, keep, keep, keep, keep, keep, gr.update(interactive=False),
            gr.update(interactive=False), gr.update(visible=True, value=msg), btn)


COLS = [("zs", "Zero-shot (off-the-shelf)"), ("ft", "Fine-tuned"), ("amb", "Fine-tuned + real ambience")]
GAL_CSS = """<style>
/* theme-aware: Gradio's own colour variables, so it reads in light AND dark mode */
.gal{font-size:14px;line-height:1.4;color:var(--body-text-color);color-scheme:light dark}
.gal .note{margin:0 0 12px;color:var(--body-text-color)}
.gal .syn{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.04em;color:#fff;background:#c62828;
  padding:1px 7px;border-radius:4px;margin-right:4px}
.gal table{width:100%;border-collapse:collapse;margin:0 0 16px;background:var(--background-fill-primary)}
.gal th{text-align:left;font-size:13px;font-weight:700;color:var(--body-text-color);padding:8px 6px 6px;
  border-bottom:1px solid var(--border-color-primary);border-top:4px solid var(--border-color-primary)}
.gal th.zs{border-top-color:#1e88e5}.gal th.ft{border-top-color:#2e7d32}.gal th.amb{border-top-color:#ef6c00}
.gal td{border-top:1px solid var(--border-color-primary);padding:4px 6px;vertical-align:middle}
.gal td.r{white-space:nowrap;font-weight:600;font-size:13px;color:var(--body-text-color)}
.gal tr.sp td{background:var(--background-fill-secondary);color:var(--body-text-color);font-weight:700;font-size:14px;
  text-transform:capitalize;padding:7px 6px}
.gal audio{height:30px;width:160px;display:block;margin:3px 0}
.gal .gn{font-weight:400;font-size:12px;text-transform:none;color:var(--body-text-color-subdued)}
.gal .na{color:var(--body-text-color-subdued)}
.gal details{margin:6px 0}
.gal summary{cursor:pointer;font-weight:700;color:var(--body-text-color)}
.gal img{max-width:100%;height:auto;border:1px solid var(--border-color-primary);border-radius:6px;margin:4px 0;background:#fff}
@media (max-width:760px){.gal audio{width:115px}.gal td.r{white-space:normal}}
</style>"""


def gallery_html() -> str:
    """Same request per row; columns = zero-shot | fine-tuned | fine-tuned + real ambience; 2 seeds per cell."""
    import html as _h
    if GAL.empty or "column" not in GAL:
        return "<p>No gallery files.</p>"
    url = lambda f: "/file=" + str((HERE / "gallery" / f).resolve())
    aud = GAL[GAL["kind"] == "audio"]
    head = "".join(f'<th class="{k}">{_h.escape(t)}</th>' for k, t in COLS)
    body = []
    for sp, g in aud.groupby("species", sort=False):
        note = str(g["group_note"].iloc[0]) if "group_note" in g and str(g["group_note"].iloc[0]) not in ("", "nan") else ""
        body.append(f'<tr class="sp"><td colspan="{len(COLS) + 1}">{_h.escape(sp)}'
                    + (f' <span class="gn">· {_h.escape(note)}</span>' if note else "") + "</td></tr>")
        for rid, gg in g.groupby("id", sort=False):
            cells = []
            for key, _ in COLS:
                c = gg[gg["column"] == key].sort_values("seed")
                tip = _h.escape(c["prompt"].iloc[0]) if len(c) else ""
                cells.append(f'<td title="prompt: {tip}">' + ("".join(
                    f'<audio controls preload="none" src="{url(f)}"></audio>' for f in c["file"]) or '<span class="na">–</span>') + "</td>")
            body.append(f'<tr><td class="r">{_h.escape(gg["request"].iloc[0])}</td>{"".join(cells)}</tr>')
    figs = GAL[GAL["kind"] == "figure"]
    imgs = "".join(f'<p><b>{_h.escape(r["prompt"])}</b><br><img loading="lazy" src="{url(r["file"])}" '
                   f'alt="{_h.escape(r["prompt"])} (SYNTHETIC audio analysis)"></p>' for _, r in figs.iterrows())
    return (GAL_CSS + '<div class="gal"><p class="note"><span class="syn">SYNTHETIC</span> Every clip here is AI-generated. '
            "Each row is one request; the columns are three models given that same request (zero-shot gets it in plain "
            "English, our fine-tuned model as score tags; hover a cell to see the prompt). Two players per cell = two "
            "variants (seeds 0 and 1, not cherry-picked). <b>Please do the listening test first.</b></p>"
            f"<table><thead><tr><th>Request</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
            + (f"<details><summary>Figures: count control and background noise vs real recordings</summary>{imgs}</details>" if imgs else "")
            + "</div>")


with gr.Blocks(title="What did the fox say? Listening test") as demo:
    gr.Markdown("# 🦊 What did the fox say?\nControllable, non-repeating animal sounds for wildlife deterrence "
                "(Norrsken Fixathon 2026 · Flox track). **Some clips here are AI-generated (synthetic).**")
    with gr.Tab("Listening test"):
        st = gr.State({})
        with gr.Group(visible=True) as intro:
            gr.Markdown("About 3 minutes. Headphones help. You will hear **7 pairs** of animal sounds: deer, wolf and "
                        "birds, and we tell you which animal each pair is. In every pair one clip is a real field recording "
                        "and one is AI-generated, with the same background level, so only the animal sound itself differs. "
                        "Pick the real one. "
                        "Anonymous: we store only your answers and a random session id.")
            expert = gr.Radio(EXPERT_OPTS, label="Which describes you best?")
            consent = gr.Checkbox(label="I agree that my anonymous answers are used in this hackathon project")
            go = gr.Button("Start", variant="primary")
        progress = gr.Markdown()
        with gr.Group(visible=False) as pair_box:
            with gr.Row():
                A = gr.Audio(label="A", type="filepath", interactive=False)
                B = gr.Audio(label="B", type="filepath", interactive=False)
            choice = gr.Radio(["A", "B"], label="Real one")
            conf = gr.Radio(["Guessing", "Fairly sure", "Very sure"], label="Confidence")
        with gr.Group(visible=False) as single_box:
            S = gr.Audio(label="Clip", type="filepath", interactive=False)
            realism = gr.Radio([1, 2, 3, 4, 5], label="How realistic? (1 = clearly fake, 5 = clearly real)")
            animal = gr.Radio(ANIMALS, label="Which animal is this?")
        fb = gr.Markdown(visible=False)
        nxt = gr.Button("Check answer", variant="primary", visible=False)
        done = gr.Markdown(visible=False)
        outs = [st, intro, pair_box, single_box, done, progress, A, B, S, choice, conf, realism, animal, fb, nxt]
        go.click(start, [expert, consent], outs)
        nxt.click(answer, [st, choice, conf, realism, animal], outs)
    with gr.Tab("Gallery (synthetic samples)"):
        gr.HTML(gallery_html())
    with gr.Tab("About"):
        att = HERE / "ATTRIBUTION.md"
        gr.Markdown(att.read_text() if att.exists() else "Attribution: see repository.")

if __name__ == "__main__":
    # GRADIO_SHARE=1 -> public https://*.gradio.live link (72 h); used when self-hosting on the VM
    demo.queue(default_concurrency_limit=8).launch(share=os.environ.get("GRADIO_SHARE") == "1",
                                                   server_name=os.environ.get("GRADIO_HOST", "127.0.0.1"),
                                                   allowed_paths=[str((HERE / "gallery").resolve())])
