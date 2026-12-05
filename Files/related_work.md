# Related work, reusable code and data (checked Sat 5 Dec, 01:30–02:00)

## BeVo, the closest prior work
[arXiv 2610.16382](https://arxiv.org/abs/2610.16382) (Oct 2026, submitted to ICASSP 2027). Project page: [persimmontian.github.io/BCAVG](https://persimmontian.github.io/BCAVG).

**Species and events:**

| Species | Events |
|---|---|
| Spotted hyena | 12,242 |
| Common marmoset | 6,000 |
| Meerkat | 5,639 |
| Goat | 3,586 |
| Zebra finch | 3,109 |
| Plains zebra | 615 |

None of these are Flox species.

**Release status:**
- **Code:** "Code Soon". No repo and no weights are available.
- **Dataset:** [HF Xinghour/BeVo](https://huggingface.co/datasets/Xinghour/BeVo). 2.96 GB of WAV files under `data/<split>/<species>/<anchor>/`, plus behaviour cards and the generated condition prompts.
- **Dataset license:** mixed. Hyena is CC BY-NC-SA, meerkat CC BY-NC, marmoset and zebra finch CC BY, zebra CC0, goat non-commercial with citation.

**Reusable recipe:**
- **Model:** a fine-tune of **TangoFlux**, which does rectified flow in a VAE latent with a FLAN-T5 text encoder and a duration input.
- **Training:** lr 1e-5, batch 64, 400 epochs, keeping the best validation checkpoint.
- **Inference:** 50 steps, CFG 4.5.
- **Caption mix:** species+behaviour 0.80, behaviour only 0.10, species only 0.05, empty 0.05.
- **Event-aware training:** each clip is encoded at its own length, with a padding mask on attention and loss. This beat plain fine-tuning (Macro-Acc 0.62 vs 0.60, FAD 1.22 vs 1.40). Zero-shot TangoFlux was far worse (Macro-Acc 0.18, FAD 6.7).

**Evaluation:**
- Species/behaviour classifier accuracy (AVEX/BEATs).
- FAD on VGGish.
- A 13-descriptor acoustic distance (AFDD).
- CLAP-FAD with AnimalCLAP and BioLingual.
- A "behaviour swap" test.

**Gap we can fill: no human listening study.** BeVo reports no real-vs-generated test and no listener ratings.

## Base model: TangoFlux
- **Links:** [github declare-lab/TangoFlux](https://github.com/declare-lab/TangoFlux), [HF declare-lab/TangoFlux](https://huggingface.co/declare-lab/TangoFlux).
- **Specs:** 515M params, 44.1 kHz, 1–30 s clips. Checkpoint is 4.06 GB (3.44 GB model + 624 MB VAE). About 3 s per 30 s clip on an A40.
- **Install and run:** `pip install git+https://github.com/declare-lab/TangoFlux`, then `TangoFluxInference(name='declare-lab/TangoFlux').generate(prompt, steps=50, duration=10)`.
- **Fine-tuning:** `tangoflux/train.py` takes `configs/tangoflux_config.yaml` with `data/train.json` / `val.json` (replace the samples with our own) and runs via `accelerate launch`. A DPO script exists too, so preference tuning on listener choices is possible later.
- ⚠️ **License: weights are non-commercial, research only** (Stability AI Community License, WavCaps terms, plus the original dataset licenses). This is fine for the hackathon. A Flox client trial is a grey zone, so Flox should confirm.

## Other generation work
| Work | Species | Method | Code/weights | Useful for us |
|---|---|---|---|---|
| BirdDiff, [arXiv 2509.00318](https://arxiv.org/abs/2509.00318) (Ecol. Inform. 2026) | birds | **denoising pre-enhancement** (+10 dB SNR), then diffusion conditioned on MFCC, species and text | none found | Denoise before training. Directly relevant to our birdsong and wind contamination. |
| ECOGEN (Methods Ecol. Evol. 2024, doi 10.1111/2041-210X.14239) | birds (says it works for mammals) | spectrogram generation for augmentation, +12% classifier accuracy | described as open source, repo not located | "Fill dataset gaps" use case and baseline |
| WhAM ([arXiv 2512.02206](https://arxiv.org/abs/2512.02206), NeurIPS 2025) | sperm whale | fine-tuned VampNet (music model) on 10k codas | [github Project-CETI/wham](https://github.com/Project-CETI/wham) + HF demo | **Template for our perceptual test.** Experts judged its generated codas against real ones. |
| Generating the Unheard ([arXiv 2609.15240](https://arxiv.org/abs/2609.15240), NeurIPS 2026) | birds (Tyrannidae, Paridae) | VAE latent + phylogeny-aligned trait space | not checked | Idea for moose/bear: borrow strength from relatives (deer family, bears) |
| GmSLM ([arXiv 2509.09198](https://arxiv.org/abs/2509.09198), EMNLP Findings 2025) | marmoset | generative spoken language model (GSLM-style) | samples page only | positioning |
| ORCA-WHISPER (Interspeech 2022), MAE-GAN (2023) | orca, dolphin | GANs | not checked | orca idea |
| VoxAudio ([arXiv 2608.12951](https://arxiv.org/abs/2608.12951)) | general "vocalised audio" | DiT flow matching + multi-reward RL | not checked | the multi-reward idea (CLAP + classifier rewards) |

## Evaluators we can use
- **AVEX** (ICLR 2026, the BeVo evaluator):
  - Code: [github earthspecies/avex](https://github.com/earthspecies/avex), `pip install avex`, weights in the HF `EarthSpeciesProject` esp-aves2 collection.
  - Plan: its embeddings plus logistic regression give the bark detector and the species classifier for adherence tests.
- **BioLingual**: zero-shot animal-sound CLAP, already in [models_and_tools.md](models_and_tools.md).
- **AnimalCLAP** (ICASSP 2026): code and models "will be" on [the project page](https://dahlian00.github.io/AnimalCLAP_Page). Not released yet.
- **NatureLM-audio** (ESP): audio-language model, good for "describe this sound" sanity checks.
- **FAD** (VGGish).

## Data for Flox species (new, 2026-12-05)
**iNaturalist research-grade observations with sound:**

| Species | Observations |
|---|---|
| Moose | **19** |
| American black bear | **19** |
| Brown bear | **3** |
| Roe deer | 648 |
| Red deer | 185 |
| Wapiti/elk | 115 |
| White-tailed deer | 163 |
| Fallow deer | 25 |
| Wild boar | 54 |

All of these are being downloaded to `Dataset/raw/inat_api/<species>/`.

| Source | What | License | Notes |
|---|---|---|---|
| [NPS Yellowstone Sound Library](https://www.nps.gov/yell/learn/photosmultimedia/soundlibrary.htm) | grizzly 6 (huff, jaw-pop, growl, roar, cubs, eating), elk 7 (6 bugles + calf), wolf 3 | **public domain** ("credit National Park Service") | No moose or deer. Download URLs are in the page HTML. |
| [NPS bear sounds](https://www.nps.gov/subjects/bears/sounds.htm) | 5 bear clips (overlaps Yellowstone) | not stated (NPS) | |
| Freesound "bear growl" | 44 hits: 28 CC0, 14 BY, 2 NC | mixed | **Mostly sound effects or humans faking it.** A few are wild (Yellowstone grizzly, Whistler black bear). "Elk bugle" has 6 hits. The moose search was rate-limited. |
| xeno-canto | some mammals | per recording | Bot-blocked for us. Needs a free API key (a team member must register). |
| Tierstimmenarchiv Berlin ([search](https://suche.tierstimmenarchiv.de/)) | ~120k recordings; filters for field vs zoo and CC license | CC BY / BY-SA / BY-NC-SA | Manual query needed. Has zoo recordings of bears and moose, probably. |
| UNH moose bioacoustics ([UNH Today 2024](https://www.unh.edu/unhtoday/2024/04/developing-bioacoustic-methods-characterize-new-hampshire-moose-populations)) | call catalogue built from public online videos, by sex and age | not released | Shows that moose calls differ by sex and age. |
| Asiatic black bear cub vocal repertoire ([figshare](https://tandf.figshare.com/articles/dataset/Vocal_repertoire_of_Asiatic_Black_Bear_i_Ursus_i_i_thibetanus_i_cubs/825725)) | 3 wild orphaned cubs | check | tiny |

**Implication:** moose and bears (~20–40 open recordings each) **cannot be learned from scratch.** We can (a) prompt the base model zero-shot, (b) fine-tune jointly on the deer family + bears so the species tag borrows shared structure, or (c) get Flox's own recordings. Option (c) is the only way to make moose/bear control credible.
