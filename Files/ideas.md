# Idea board

Each idea must satisfy the brief: **fine-tune a TTS model → controllable animal sounds**, with control signals that aren't just human words (tags, notes, scores).
**Flox feedback (Fri evening):** what they care about most in Track C is **controllability**: can a prompt reliably steer the generated sound?

---

## Idea 1: Tree-to-Bird translator 🌳→🐦
**Pitch:** Trees already "call" birds for help, but chemically. Caterpillar-damaged trees release volatiles that attract great tits and blue tits, which learn this cue ([Mäntylä et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7487227)). We translate the tree's state into a channel birds actually hear: generated, controllable bird vocalisations.

- **Input → control tags:** tree/site situation + intent.
  - `attract`: pest outbreak → songs and contact calls of insectivores (great tit, blue tit) for natural pest control.
  - `repel`: ripe fruit, airport or wind turbine → alarm, distress or mobbing calls of the problem species (starling, gull, jackdaw).
- **Why generate rather than replay:** birds habituate to repeated playback, the classic failure of bird scarers. Endless controllable variation addresses this.
- **Data:** our strongest. WABAD (92k boxed bird calls), iNatSounds (810 h of birds), and xeno-canto's call-type field (song / call / alarm call / flight call), which maps onto attract vs. repel.
- **Science caveat:** plant sounds themselves are **ultrasonic** (20–100 kHz; [Khait et al. 2023](https://pubmed.ncbi.nlm.nih.gov/37001499/)) and **birds can't hear them**. Moths can ([eLife 2025](https://elifesciences.org/articles/104700)). Plant clicks can be an optional "tree stress sensor" input and a nice slide, but they stay off the critical path. The plant recordings are tiny anyway (~10 MB on [Dryad](https://datadryad.org/dataset/doi%3A10.5061/dryad.jwstqjqf7)).
- **Open question:** lead with attract (more original) or repel (closer to Flox's deterrence business)?

## Idea 2: Orca 🐋, ecotype-conditioned call generation
**Pitch:** generate killer-whale calls conditioned on population/ecotype (Southern Resident, Northern Resident, Bigg's/transient, offshore). Orca dialects are real "cultural" vocal traditions, a vivid example of a non-human communication system.

- **Data:** [datasets_orca.md](datasets_orca.md).
  - Best labels: NOAA DCLDE (~225k annotations with ecotype + time/frequency boxes).
  - Quick start: Zenodo 15390884 (3.5 GB of clean clips), Zenodo 7706395 (140 MB of Gulf of Alaska calls sorted by ecotype, CC0), Zenodo 4996664 (70 MB, 9 call types, CC0).
- **Gap:** no downloadable audio labelled with the classic N1–N47 / S1–S44 call types, so the control tags are ecotype or population, not call type.
- **Risks:** orca energy sits above 12 kHz, so the model must run at ≥44.1 kHz. It's marine, outside Flox's land/road/rail framing. Prior art: ORCA-WHISPER (GAN for detector augmentation).

## Candidate 3: Controllable roe deer sounds 🦌 (Flox's own example)
Feasibility analysis: [feasibility_roe_deer.md](feasibility_roe_deer.md). Short version: **structural control (how many barks, how fast, how loud/close) is very feasible. Semantic control beyond "bark/alarm" is not, with open data.**
