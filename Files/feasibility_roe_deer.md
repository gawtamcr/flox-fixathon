# Can a prompt steer a generated roe deer sound? Feasibility (2026-12-04, Fri night)

**Short answer: yes for *structural* control, and it can be measured. Barely for *semantic* call-type control. No for sex/age/individual.** The limit is labels, not the technology: text-conditioned animal vocalisation generation already works (see "Prior art").

## 1. What data exists for roe deer

| Source | Size | Labels | License | Status |
|---|---|---|---|---|
| iNaturalist API (our `inat_fetch.py`) | **698** research-grade sound files (+144 unverified). **567 openly licensed.** Median clip ~31 s. | Species only. Sex on 67 obs (59 ♂), life stage on 77. 28 observer notes mention "bark". | mostly CC-BY-NC | ✅ catalogued; 40 downloaded and analysed |
| iNatSounds 2024 | 131 recs / 58 min (a subset of the above) | species only | NC research | ✅ |
| xeno-canto (scout report: [datasets_roe_deer.md](datasets_roe_deer.md)) | 209 foreground recs, ~4.4 h | **Call-type tags**: call 88 · alarm call 68 · mating 7 · begging (fawn) 2 · agonistic 2 | 156 BY-NC-SA, **47 BY-NC-ND (exclude from training: no derivatives)**, few CC0/BY-SA | ⚠️ scout-reported; the site is behind a bot challenge, so we couldn't independently re-verify |
| Tierstimmenarchiv Berlin, Freesound, Macaulay | a handful each | some "Bellen" (bark) labels | mixed | no bulk access, so low priority |
| Research datasets (Reby et al. barking contexts) | — | — | — | ❌ not public |

**Sweden-specific:** ~17 xeno-canto recordings (scout count) and very few on iNat. Most data is from FR/DE/AT/IT. Recording months peak April–June, the territorial barking season.

## 2. What the audio actually looks like (40-file sample)
![sample](figures/roe_deer_sample_montage.png)

- **Bark series are clearly visible** in many files: broadband bursts of ~0.3–0.6 s with most energy at 0.5–4 kHz, repeated every ~3–6 s. Bandwidth is fine for any 24 kHz+ model.
- **Problem 1: dawn chorus.** Spring field recordings are full of birdsong. A naive energy detector counts birds as calls (several files above show this), so we need a bark detector, not just energy thresholds.
- **Problem 2: quality varies.** Some files are compressed or low-passed at ~4 kHz, some are near-silent with faint distant barks, and handling noise and wind are common.
- **Rough usable estimate:** ~1–2 h of audio that contains barks, i.e. on the order of a few thousand individual barks after cleaning. This is an estimate and needs the bark detector to confirm.

## 3. Which controls are feasible

| Control axis | Example prompt fragment | Labels come from | Feasibility |
|---|---|---|---|
| **Number of calls** | `3 barks` | automatic segmentation (bark detector) | ✅ high. Unlimited free labels, measurable. |
| **Tempo / urgency** (inter-bark interval) | `fast series`, `interval 2s` | automatic | ✅ high |
| **Call duration, pitch, brightness** | `short`, `low`, `harsh` | automatic (librosa descriptors) | ✅ high |
| **Loudness / distance** | `close`, `distant` | automatic (level, SNR, reverb proxy) | ✅ medium-high |
| **Background / environment** | `quiet forest`, `dawn chorus`, `wind`, `road` | auto-classifier (BirdNET for birds) + simple features | ✅ medium |
| **Species** | `roe deer` vs `red deer` vs `red fox` | dataset labels | ✅ high if we add other species (red deer 214, fox 1,217 on iNat) |
| **Call type** | `alarm bark` vs `contact call` vs `fawn call` | xeno-canto tags + manual labelling | ⚠️ bark/alarm only. Fawn (2) and mating (7) are too rare to learn. |
| **Behavioural context** (alarm vs territorial) | `alarmed by predator` | not separable from audio, only weakly from tags | ❌ mostly not |
| **Sex / age / individual** | `buck`, `doe`, `fawn` | 67 sex labels, mostly ♂ | ❌ |

This is the brief's "tags, musical notes" idea made concrete. We represent a vocalisation as a **score**, e.g. `<roe_deer> <bark dur=0.4> <rest 2.5> <bark dur=0.4> <rest 2.5> <bark> | env=forest dist=near`, rather than as words. It's also non-anthropocentric: the units are the animal's own call events.

## 4. How we'd prove controllability (what Flox asked for)
Use the **same bark detector** on the generated audio to check whether the prompt was obeyed:
- **Count accuracy:** prompt "N barks" → detected N? (confusion matrix for N = 1…6)
- **Tempo error:** requested vs. measured inter-bark interval (scatter plot, ideally on the diagonal)
- **Distance/loudness:** requested near/far vs. measured level
- **Realism:** Fréchet Audio Distance vs. held-out real barks; zero-shot species check with BioLingual (does an independent model hear "roe deer"?)
- **Baseline:** the same prompts on an off-the-shelf text-to-audio model (zero-shot). We expect it to ignore counts and tempo, which shows the value of fine-tuning.

A **controllability matrix** (prompt grid × measured output) is a strong 60-second demo visual.

## 5. Pipeline sketch (fits the ~20 h left)
1. **Data** (2–3 h): fetch ~500 iNat + xeno-canto (minus ND) files. Segment them. Train a quick **bark-vs-other classifier**: hand-label ~150 segments, then run logistic regression on pretrained audio embeddings to drop birdsong.
2. **Auto-captions** (1 h): turn descriptors into score tokens plus a short description per clip (bark bouts of 3–15 s).
3. **Fine-tune** (Nebius H100, 2–4 h). Options:
   - **Parler-TTS** (Apache-2.0): description = species/env/distance, "transcript" = score tokens. This is literally a TTS.
   - **Stable Audio Open**: more robust audio, but less of a "TTS".
4. **Evaluate + demo** (3–4 h): controllability matrix, listening examples, deck, video.

## 6. Risks
- Birdsong contamination → bark detector (above). This is the most important early task.
- Small data → mix in other deer and canids for pretraining, or start from a model that already makes animal sounds.
- **Semantic control is what Flox may actually want** ("alarm" vs "contact" meaning). Open data supports only bark/alarm, so we need to ask (see questions).
- Licenses: all NC, and exclude ND files. Attribute in the deck. Label every generated sample as synthetic.
- Ethics/efficacy: playing alarm barks near roads could habituate deer. Variation helps, but field efficacy is untested, so we state it as future work.

## 7. Prior art (position against it)
- **BeVo: "Behavior-Conditioned Animal Vocalization Generation"** ([arXiv 2610.16382](https://arxiv.org/abs/2610.16382), Oct 2026). Natural-language behaviour descriptions → vocalisations. 6 species, 31k events, ~524 min, rectified-flow generator. The authors say the dataset is on their [project page](https://persimmontian.github.io/BCAVG). Not yet checked which species, or whether code or weights are released. **Closest prior work; check first.**
- GmSLM (generative marmoset "spoken language" model, 2025), ORCA-WHISPER (orca GAN, 2022), WhAM (sperm whale, 2025).
- **Our angle vs. BeVo:** a data-scarce wild species from citizen-science audio, **structural/score-based control with measured adherence**, and a concrete Flox deployment use (steerable, non-repeating deterrent playback).
