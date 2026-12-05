# Fixathon: "What Did the Fox Say?" (Flox · controllable animal sound generation)

Team of 4 at **Norrsken Fixathon Stockholm, 4–5 Dec 2026**. Challenge: **Physical AI → Track 1 (Flox) → Alternative C**.
**Hard deadline: Sat 5 Dec 16:00 (no extensions).** Deliverables: Google Slides deck, a **45–60 s demo video with voiceover**, and a prototype link. The jury judges *after* the event from those alone.

## The ask (verbatim core)
"Fine-tune a text-to-speech model to generate **controllable** animal sounds, exploring the foundations of a Text-to-Animal-Communication model. Be mindful of **anthropocentric biases**. Words and syllables may not be the best fit. Experiment with **tags, musical notes or other ways of representing animal vocalisations**." Use cases: smarter wildlife interactions (Flox uses animals' own signals to steer them away from roads, rails and airports) and filling gaps in bioacoustic datasets where real recordings are rare. Official tip: **compare acoustic characteristics of generated sounds with real recordings.**

Read before doing substantive work:
- [Files/track_brief.md](Files/track_brief.md): our alternative and the key phrases the jury will look for
- [Files/event_info.md](Files/event_info.md): agenda, submission, judging criteria, credits
- [Files/datasets.md](Files/datasets.md): verified dataset availability, sizes, licenses, per-species counts
- [Files/models_and_tools.md](Files/models_and_tools.md): candidate TTS / text-to-audio models, codecs, evaluators, compute
- [Files/challenge_physical_ai_full.md](Files/challenge_physical_ai_full.md): full organiser page (verbatim)

## Ground rules (from the brief and the team)
- **Small, working, credible > ambitious, incomplete.** Every hour counts. Prefer the path that gets an end-to-end demo first, then improve it.
- **Never present synthetic audio as real observations.** Label generated audio clearly in files, plots, the deck and the video.
- Be explicit about assumptions, limitations and uncertainty. Compare against real recordings and a simple baseline.
- Mostly **non-commercial** data licenses. Keep attribution (`metadata.csv`) and credit the sources in the deck.
- **Never commit secrets** (Nebius promo codes and keys, HF tokens, Claude claim links). Use `.env` (git-ignored).
- Nebius GPU credits are **$100 for the whole team**. Stop VMs when idle and test pipelines locally on tiny subsets first.

## Repo layout
```
.claude/agents/
  dataset-scout.md     # subagent: web-scouts + verifies datasets for a given animal → Files/datasets_<slug>.md
Code/
  data/download.py     # Zenodo + iNatSounds downloader (md5-verified, resumable, selective)
  data/inat_fetch.py   # per-species iNaturalist API fetcher (license filter, attribution log, →WAV)
  requirements.txt     # base env; add model-specific deps once chosen
  setup_env.sh         # creates ./.venv (Python 3.11) + installs requirements
Dataset/
  raw/<source>/        # untouched downloads (git-ignored). Treat as untrusted data.
  processed/           # clips/features we derive (git-ignored)
Files/                 # challenge docs, research notes, deck/video assets
```

## Commands
```bash
bash Code/setup_env.sh && source .venv/bin/activate        # env (torch MPS works on the M3)
python Code/data/download.py --list                         # all files + sizes per dataset
python Code/data/download.py dcase2021 --files Development_Set.zip --extract
python Code/data/download.py fasd13 --files MS.zip HW.zip --extract
python Code/data/inat_fetch.py "Vulpes vulpes" --max 300 --to-wav 22050
python Code/analysis/segment_calls.py Dataset/raw/inat_api/capreolus_capreolus --out Dataset/processed/roe_deer --montage 14
```
`segment_calls.py` is energy-based: it over-counts birdsong in spring field recordings. Pair it with a bark/call classifier before trusting the counts.

### Generation pipeline (wolf + deer alarm barks, TangoFlux)
```bash
python -I Code/data/build_clips.py cut                          # raw iNat -> 3-10 s clips + descriptors
python -I Code/eval/biolingual.py --dir Dataset/processed/clips --out Dataset/processed/clips/biolingual_raw.csv --emb Dataset/processed/clips/emb.npz
python -I Code/data/build_clips.py captions --scores Dataset/processed/clips/biolingual_raw.csv --location-prefix Dataset/processed/clips
VM=<ip> bash Code/remote/sync.sh push                           # code + kept clips -> Nebius VM (key ~/.ssh/id_nebius_fixathon, user fixathon)
# on the VM: bash Code/remote/bootstrap_vm.sh; python Code/gen/patch_tangoflux.py ~/work/TangoFlux
python Code/gen/generate.py --prompts Code/gen/prompts_v0.csv --tag v0 --out ../out/pack_v0   # zero-shot pack
bash Code/gen/run_finetune.sh Code/gen/finetune.yaml            # fine-tune (smoke: finetune_smoke.yaml)
python Code/gen/export_ckpt.py ../runs/ft1/best ../ckpt/tangoflux_base ../ckpt/ft1_best
python -I Code/eval/controllability.py --gen <dir> --fig Files/figures/ctrl_<tag>.png   # prompt -> measured count
python -I Code/eval/diversity.py --gen <dir> --real Dataset/processed/clips --captions Dataset/processed/tf_data/clips_captioned.csv
python -I Code/study/make_study.py --gen v0=<dir> --gen v1=<dir>   # HF Space folder in Dataset/processed/space
```
TangoFlux weights are non-commercial research only. All generated files are named `SYNTHETIC_*`.

### Realism, birds, sharing (Sat)
```bash
python -I Code/gen/add_ambience.py --gen Dataset/processed/pack_v1 --out Dataset/processed/pack_v1_amb   # real field ambience, level-matched
python -I Code/eval/acoustics.py --set "fine-tuned=Dataset/processed/pack_v1" --set "+ ambience=Dataset/processed/pack_v1_amb" --fig Files/figures/acoustics_real_vs_gen.png
bash Code/gen/run_birds.sh            # VM: goose/jackdaw/crow end to end -> 6-species model + evals (after inat_fetch loop)
python -I Code/review/birds_results.py --examples ctrl_birds6e3   # pulled results -> tables, page.json, figures
python -I Code/study/make_gallery.py  # study app gallery only (3 model columns per request); stimuli untouched
python -I Code/static_space/build_space.py && python -I Code/static_space/upload_space.py   # jury page
```

### Sharing / listening test
- Public sample gallery (HF dataset viewer): https://huggingface.co/datasets/Gawtam/fixathon, built by `Code/review/make_hf_dataset.py --upload`.
- Listening test: HF Gradio Spaces need PRO, so the same app (`Code/study/app.py`, gradio 4.44.1 with pydantic 2.10.6 / fastapi 0.112.4 pinned) runs on the VM in tmux `study` at http://195.242.10.214:7860 (QR: `Files/figures/listening_test_qr.png`). Answers go to the private dataset `Gawtam/fixathon-responses` (CommitScheduler, ~1 min). Token on the VM: `~/work/.hf_env` (chmod 600). Gradio share links are broken in 4.44 (tunnel API changed).
- Jury prototype page (static HF Space, no server): https://gawtam-fox-prototype.static.hf.space, built by `Code/static_space/build_space.py`.
- Deck draft: `Files/deck/what_did_the_fox_say.pptx` (build script `Code/deck/build_deck.js`, pptxgenjs).
- Local review page: `python -I Code/review/make_review.py` → `Dataset/processed/review/index.html`.

Ideas and decisions live in [Files/ideas.md](Files/ideas.md). Roe deer controllability analysis: [Files/feasibility_roe_deer.md](Files/feasibility_roe_deer.md). Prior work (BeVo, TangoFlux, evaluators) and moose/bear data: [Files/related_work.md](Files/related_work.md). Current plan: [Files/plan_overnight.md](Files/plan_overnight.md).

## Environment facts
- Local: MacBook M3, 16 GB RAM, ~107 GB free disk, Python 3.11 venv in `.venv`, torch with MPS. No ffmpeg; macOS `afconvert` handles m4a/mp3→wav.
- GPU: Nebius AI Cloud (H100 recommended for fine-tuning). Access codes arrive by team email.
- Run Python that reads downloaded data with `-I` and from the repo root, never from inside `Dataset/`.
