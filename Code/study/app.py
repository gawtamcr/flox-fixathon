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
N_PAIRS, N_SINGLES = 10, 6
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
    models = list(dict.fromkeys(P["model"]))  # stratified by condition; the newest condition gets the remainder
    per = {m: N_PAIRS // len(models) for m in models}
    per[models[-1]] += N_PAIRS - sum(per.values())
    pairs = pd.concat([P[P["model"] == m].sample(n=min(per[m], int((P["model"] == m).sum()))) for m in models]).sample(frac=1)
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
    """Return updates for: intro, pair_box, single_box, done_box, progress, A, B, single_audio, choice, conf, realism, animal."""
    n = len(st["trials"])
    if st["i"] >= n:
        npairs = sum(t["kind"] == "pair" for t in st["trials"])
        msg = (f"### Thank you! 🦊\nYou picked the real recording in **{st['correct']} of {npairs}** pairs. "
               "50% would mean the AI sounds are indistinguishable from real recordings for human ears.\n\n"
               "*All AI-generated clips in this study are synthetic and are never presented as real observations.*")
        return (gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True, value=msg),
                "", None, None, None, None, None, None, None)
    t = st["trials"][st["i"]]
    prog = f"**Clip {st['i'] + 1} / {n}**"
    if t["kind"] == "pair":
        return (gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False),
                prog, p(t["A"]), p(t["B"]), None, None, None, None, None)
    return (gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False),
            prog, None, None, p(t["file"]), None, None, None, None)


def start(expert, consent):
    if not consent:
        raise gr.Error("Please tick the consent box to start.")
    if STIM.empty:
        raise gr.Error("Stimuli not loaded yet.")
    st = new_session(expert)
    return (st, *render(st))


def answer(st, choice, conf, realism, animal):
    t = st["trials"][st["i"]]
    row = {"sid": st["sid"], "expert": st["expert"], "trial": st["i"], "kind": t["kind"], "item_id": t["item_id"],
           "species": t["species"], "model": t["model"], "ts": time.time()}
    if t["kind"] == "pair":
        if choice not in ("A", "B"):
            raise gr.Error("Pick A or B.")
        ok = choice == t["real_is"]
        st["correct"] += int(ok)
        row.update({"choice": choice, "real_is": t["real_is"], "correct": ok, "confidence": conf})
    else:
        if realism is None or animal is None:
            raise gr.Error("Rate realism and pick an animal.")
        row.update({"is_real": t["is_real"], "realism": int(realism), "animal": animal})
    save(row)
    st["i"] += 1
    return (st, *render(st))


with gr.Blocks(title="What did the fox say? Listening test") as demo:
    gr.Markdown("# 🦊 What did the fox say?\nControllable, non-repeating animal sounds for wildlife deterrence "
                "(Norrsken Fixathon 2026 · Flox track). **Some clips here are AI-generated (synthetic).**")
    with gr.Tab("Listening test"):
        st = gr.State({})
        with gr.Group(visible=True) as intro:
            gr.Markdown("About 5 minutes. Headphones help. You will hear **10 pairs** (one real recording, one "
                        "AI-generated: pick the real one) and **6 single clips** (rate realism, name the animal). "
                        "Anonymous: we store only your answers and a random session id.")
            expert = gr.Checkbox(label="I work with wildlife / I'm from Flox")
            consent = gr.Checkbox(label="I agree that my anonymous answers are used in this hackathon project")
            go = gr.Button("Start", variant="primary")
        progress = gr.Markdown()
        with gr.Group(visible=False) as pair_box:
            gr.Markdown("**Which one is the real recording?**")
            with gr.Row():
                A = gr.Audio(label="A", type="filepath", interactive=False)
                B = gr.Audio(label="B", type="filepath", interactive=False)
            choice = gr.Radio(["A", "B"], label="Real one")
            conf = gr.Radio(["Guessing", "Fairly sure", "Very sure"], label="Confidence")
        with gr.Group(visible=False) as single_box:
            S = gr.Audio(label="Clip", type="filepath", interactive=False)
            realism = gr.Radio([1, 2, 3, 4, 5], label="How realistic? (1 = clearly fake, 5 = clearly real)")
            animal = gr.Radio(ANIMALS, label="Which animal is this?")
        nxt = gr.Button("Next", variant="primary")
        done = gr.Markdown(visible=False)
        outs = [st, intro, pair_box, single_box, done, progress, A, B, S, choice, conf, realism, animal]
        go.click(start, [expert, consent], outs)
        nxt.click(answer, [st, choice, conf, realism, animal], outs)
    with gr.Tab("Gallery (synthetic samples)"):
        gr.Markdown("Every clip below is **AI-generated (SYNTHETIC)** from the prompt shown. Same prompt, different "
                    "seeds → a new variant each time: the idea behind non-repeating deterrents.")
        if not GAL.empty:
            for sec, g in GAL.groupby("section", sort=False):
                gr.Markdown(f"### {sec}")
                for _, r in g.iterrows():
                    path = HERE / "gallery" / r["file"]
                    if str(r["file"]).endswith(".png"):
                        gr.Image(str(path), label=r["prompt"], show_label=True)
                    else:
                        gr.Audio(str(path), label=f"{r['prompt']}  [{r['model']}]", interactive=False)
    with gr.Tab("About"):
        att = HERE / "ATTRIBUTION.md"
        gr.Markdown(att.read_text() if att.exists() else "Attribution: see repository.")

if __name__ == "__main__":
    # GRADIO_SHARE=1 -> public https://*.gradio.live link (72 h); used when self-hosting on the VM
    demo.queue(default_concurrency_limit=8).launch(share=os.environ.get("GRADIO_SHARE") == "1",
                                                   server_name=os.environ.get("GRADIO_HOST", "127.0.0.1"))
