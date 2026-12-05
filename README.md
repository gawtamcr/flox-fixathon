# What Did the Fox Say? 🦊

Norrsken Fixathon Stockholm 2026 · Physical AI · Track 1 (Flox) · **Alternative C: controllable animal sound generation**

**Deadline: Sat 5 Dec, 16:00**. Submit a deck, a 45–60 s video with voiceover and a prototype link.

## Quick start
```bash
bash Code/setup_env.sh          # creates .venv (Python 3.11) with torch, librosa, transformers…
source .venv/bin/activate
python Code/data/download.py --list
```

## Docs
| File | What |
|---|---|
| [Files/track_brief.md](Files/track_brief.md) | Our challenge, verbatim, plus what the jury will look for |
| [Files/event_info.md](Files/event_info.md) | Agenda, submission, judging, credits |
| [Files/datasets.md](Files/datasets.md) | Which datasets are available, sizes, licenses, per-species counts |
| [Files/models_and_tools.md](Files/models_and_tools.md) | Candidate models, codecs, evaluation tools, compute |
| [CLAUDE.md](CLAUDE.md) | Context for Claude Code / AI agents working in this repo |
| [.claude/agents/dataset-scout.md](.claude/agents/dataset-scout.md) | Subagent: in Claude Code, ask *"use the dataset-scout agent to find datasets for &lt;animal&gt;"*. It writes `Files/datasets_<animal>.md`. |

## Data
Raw data lives in `Dataset/raw/` and is never committed. Get it with `Code/data/download.py` (Zenodo / iNatSounds) or `Code/data/inat_fetch.py` (per-species iNaturalist audio). Generated audio must always be labelled as synthetic.
