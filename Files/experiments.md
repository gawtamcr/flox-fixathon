# Experiment log: what works best

All numbers are on our own data: train 1,028 clips (99 min), val 126, test 66 (split by iNat observation).
Sets: grey wolf (howl/bark), roe deer (alarm bark), red deer (alarm bark/roar). Base model: TangoFlux (declare-lab).

**Yardsticks**
- `val_masked`: fixed-seed flow-matching loss on frames that contain real audio, from `Code/gen/eval_loss.py`. Lower is better. It's comparable across runs. The loss train.py logs is not: it uses random noise and timesteps (±0.02) and is ~80% zero-padding.
- **Species**: share of generated clips that BioLingual (an independent zero-shot model) hears as the requested species. From `Code/eval/biolingual.py`.
- **Count**: requested vs detected number of calls on the 24-prompt × 4-seed control grid. From `Code/eval/controllability.py`, an energy detector. It's unreliable for long wolf howls.

## Leaderboard (control metrics from seeded grids: 24 prompts × 4 seeds = 96 distinct clips; roe n=72, wolf n=24)
| checkpoint | val_masked ↓ | roe species | roe count exact / ±1 / corr | roe interval corr | wolf species | wolf count ±1 / corr |
|---|---|---|---|---|---|---|
| **ft1 epoch 10** (lr 2e-5, full loss, 10 ep) **← final** | 1.012 | 56 % | **35 %** / 76 % / 0.62 | −0.18 | 100 % | **96 %** / 0.55 |
| sweep: masked, lr 1e-4, 6 ep | 1.010 | **58 %** | 26 % / 75 % / **0.65** | −0.04 | 100 % | 79 % / 0.13 |
| C: masked + composed clips, lr 1e-4, 8 ep | **1.008** | 36 % | 28 % / 67 % / 0.56 | 0.01 | 88 % | 96 % / **0.61** |
| sweep: masked, lr 5e-5, 6 ep | 1.011 | – | – | – | – | – |
| sweep: masked, lr 2e-5, 6 ep | 1.016 | – | – | – | – | – |
| zero-shot TangoFlux | 1.338 | 0 % (dog bark) | 26 % / 58 % / 0.62 | −0.17 | 88 % | 75 % / 0.46 |

Binomial SE at n=72 is about ±6 points, so the fine-tuned rows differ mostly within noise. The clear effects:
fine-tuning vs zero-shot (species 0 → ~56 %, loss −24 %); composed clips hurt roe realism (36 %) but help wolf counts.

## Runs
### ft1: baseline fine-tune (Sat 02:35–03:25, stopped at epoch 13 of 40)
- **Setup:** lr 2e-5 with linear decay over 40 epochs, warmup 100. Batch 8 × grad-accumulation 2. bf16. Full (unmasked) loss.
- **Logged val loss:** 1.58 → 1.537 (epoch 6), then flat or noisy at 1.545–1.565.
- **Fixed-seed val_masked:**
  - base: 1.338
  - epoch 6: 1.015
  - epoch 10: 1.012
  - So fine-tuning gave −24%, and it plateaued after about epoch 6.
- **Control grid at epoch 10 vs zero-shot:**
  - Roe deer species: 0 → 100%.
  - Roe deer count, exact: 44 → 56%. Within ±1: 67 → 89%. Correlation: 0.57 → 0.76.
  - **Interval tag not followed:** asking for 1 s or 2 s both give ~1.9 s.
  - **Distance tag:** barely followed, about +2 dB.
- **Red deer:** prompts are heard as roe deer (species score 0.30). There were only 75 red deer training clips against 780 roe deer.

### ⚠️ Bug found Sat 03:55: all seeds gave identical audio
- **Cause:** upstream `TangoFluxInference.generate()` never passes a seed. `inference_flow()` then calls `torch.manual_seed(0)` itself, so every "variant" was a byte-identical copy (checked with md5).
- **Fix:** `Code/gen/tf_local.generate_seeded()` passes the seed through, and `generate.py` now uses it.
- **Affected:** everything generated before the fix (pack_v0, ctrl_v0, ctrl_v1e10, pack_v1e10_deer).
  - The per-prompt results stand.
  - But n was effectively 24 prompts, not 96 clips.
  - The "variants" in the gallery, the study stimuli and the two early Flox packs were duplicates. The packs are now renamed DO-NOT-SEND.
- **Re-run:** both baseline grids are regenerated with real seeds (`ctrl_v0s`, `ctrl_v1e10s`).
- **Variation numbers:** for the duplicated sets the variation metric was 0 by construction. Only seeded sets give meaningful variation numbers.

### Sweep 1: masked loss × learning rate (Sat 03:30–)
- **Setup:** `TF_MASKED_LOSS=1`, so the loss covers only frames with real audio, plus 0.5 s (BeVo-style). 6 epochs from the pretrained model, warmup 50, linear decay to 0. lr ∈ {2e-5, 5e-5, 1e-4}.

| run | val_masked ↓ | val_full | logged val (masked, noisy) |
|---|---|---|---|
| masked, lr 2e-5 | 1.0158 | 0.7976 | 1.129 → 1.057 |
| masked, lr 5e-5 | 1.0112 | 0.7990 | 1.091 → 1.053 |
| masked, lr 1e-4 | **1.0104** | 0.8042 | 1.083 → 1.053 |

- **Reading lr 2e-5:** the masked loss equals the unmasked baseline (1.012–1.015), so masking alone doesn't help at this lr. val_full is worse, as expected, because the padding is no longer trained.


### Variation / copying / realism distance (BioLingual embeddings, seeded grids; `Code/eval/diversity.py`)
| | zero-shot v0s roe | v1e10s roe | zero-shot v0s wolf | v1e10s wolf |
|---|---|---|---|---|
| variation between seeds of one prompt (cosine dist.) | 0.33 | 0.26 | 0.25 | 0.28 |
| reference: two random real recordings of the species | 0.39 | 0.39 | 0.48 | 0.48 |
| nearest training clip, generated (median) | 0.33 | 0.18 | 0.18 | 0.16 |
| nearest training clip, held-out real (median) | 0.16 | 0.16 | 0.19 | 0.19 |
| share of generated closer than p5 of real (copy flag; ~5 % expected) | 0 % | 3 % | 21 % | 33 % |
| Fréchet distance gen vs real test (reference real train vs test) | 1.02 (0.27) | **0.55** (0.27) | 0.75 (0.58) | 0.71 (0.58) |
- **Reading:**
  - Fine-tuned variants differ from each other by about 2/3 of the real-vs-real spread, so they are genuine variants (anti-habituation).
  - Roe deer is no closer to the training set than new real recordings are, so it isn't memorising.
  - **Wolf has a copy risk:** 33% of clips are flagged, from only ~100 wolf training clips.
  - Roe deer moved much closer to the real distribution.


### C: masked loss + 800 composed clips (lr 1e-4, 8 epochs; Sat 04:24–04:56 UTC)
- **Setup:** `train_mix.json` = 1,235 real entries + 800 composed (roe 350, red 250, wolf 200).
- **Loss:** val_masked 1.0084, the lowest so far, but within noise.
- **Control grid:**
  - Roe species dropped to 36%. The composed clips likely sound less natural, with splice edges and level steps.
  - Wolf count improved: ±1 96%, correlation 0.61.
  - **Interval is still not followed** (correlation 0.01), even though 28% of the data had exact interval captions.
- **Conclusion:** composition with numeric interval captions doesn't teach tempo. Next hypothesis: FLAN-T5 doesn't map numbers in text well, so run D tries tempo words.

### Decision (Sat 07:35 UTC)
- **Final model:** ft1 epoch 10. Best exact roe count and wolf counts, species ties with the sweep winner, and it's fully characterised.
- **CFG:** 4.5 for the packs. A CFG 3 vs 7 test runs afterwards.

### D: tempo words instead of numeric intervals (masked, lr 5e-5, 8 ep; started 07:36 UTC)
- Captions say `tempo: fast | medium | slow` (<1.25 s, 1.25–2.25 s, >2.25 s) instead of `interval: X s`. Data is real + composed.
- Probe: `prompts_ctrl_tempo.csv`, roe deer 2–4 barks × fast (1.0 s) / slow (2.5 s) × 8 seeds, compared with ft1 epoch 10 on the same prompts.
- **Result (finished 08:24 UTC), n = 56 per model:**

| | median gap, "fast" | median gap, "slow" | interval corr | count ±1 | count corr | roe species |
|---|---|---|---|---|---|---|
| D (tempo words) | 1.67 s | **2.05 s** | **0.35** | 55 % | 0.24 | 57 % |
| ft1 epoch 10 (numeric interval tags) | 1.70 s | 1.70 s | 0.10 | **71 %** | **0.50** | **68 %** |

- **Reading:** tempo words give the first real signal of tempo control (slow ≈ 0.4 s slower than fast), but count accuracy and species drop. That's not a better trade-off than ft1 for the packs. A future run could combine tempo words with the plain (non-composed) data, since composed clips hurt realism in run C.

## Inference settings
- 50 steps. CFG test on ft1 epoch 10 (control grid, n = 96):

| CFG | roe species | roe count exact / ±1 / corr | wolf species | wolf count ±1 |
|---|---|---|---|---|
| 3.0 | 49 % | **43 %** / **85 %** / 0.61 | 96 % | 88 % |
| **4.5 (used)** | **56 %** | 35 % / 76 % / **0.62** | **100 %** | **96 %** |
| 7.0 | 53 % | 24 % / 65 % / 0.59 | 100 % | 88 % |

- **Reading:** lower guidance follows the count better but sounds less like the species; higher guidance is worse on both. CFG 4.5 stays.

## Real field ambience (Sat 10:50–11:15, `Code/gen/add_ambience.py`, `Code/eval/acoustics.py`)
- **Problem measured** (peak-to-floor = loudest 50 ms frame minus 10th-percentile frame; background = quietest 20 % of frames):

| set | roe peak-to-floor | roe bg centroid | wolf peak-to-floor | wolf bg centroid |
|---|---|---|---|---|
| real held-out recordings | 24.7 dB | 1.09 kHz | 14.2 dB | 0.78 kHz |
| zero-shot TangoFlux | 35.9 dB (too clean) | 0.53 kHz | 39.3 dB (too clean) | 0.87 kHz |
| fine-tuned (pack v1, as generated) | 24.1 dB | 2.38 kHz (hissy) | 15.8 dB | 0.65 kHz |
| Flox pack v1 `audio/` (our denoising) | 38.1 dB (too clean) | 5.40 kHz | 18.8 dB | 0.67 kHz |
| **fine-tuned + real ambience** | **23.0 dB** | **1.24 kHz** | **15.2 dB** | **0.72 kHz** |

- **Method:**
  - Beds come from call-free stretches of ONE train-split recording of the same species (`compose_clips.quiet_stretches` / `bed_from`). Clips with voices or traffic are excluded by BioLingual.
  - Deer: the generated hiss is gated out first (`make_pack.denoise`). Wolf keeps its background, which was already real-like, and gets ambience under it.
  - Each clip gets a target level drawn from the real recordings of its species, rank-matched so the set reproduces the real distribution, and the bed gain is calibrated on the mix.
- **What didn't work first:**
  - Adding ambience under the generated background left the hiss dominant (centroid 2.4 → 2.2 kHz).
  - Random targets made the set noisier than real, because clips can only get noisier (the minimum of two distributions).
  - De-hissing wolf made it cleaner than real.
- **Species check (BioLingual, p ≥ 0.5):** roe 62 → 64 %, wolf 86 → 92 %, red deer 37 → 37 %. Ambience doesn't hurt recognition.
- **Remaining artefact:** a narrow band near 8–9 kHz in generated deer audio that real recordings don't have. Real iNat audio is also low-passed near 10 kHz by compression.
- **Used in:**
  - Flox pack v2 (`audio_ambient/`, 47 clips, 36 credited ambience sources).
  - Listening-test condition `v1amb` (10 deer pairs + 4 singles; the held-out wolf pool ran out). Pair sampling is now stratified 3 / 3 / 4 per listener.
  - Prototype page section "Real-sounding background".

## Scalability: birds (Sat 10:44–11:45, `Code/gen/run_birds.sh`, `Code/review/birds_results.py`)
- **Setup:**
  - 3 airport / bird-strike species: Canada goose, jackdaw, hooded crow.
  - 250 iNat recordings each, open licences, ND excluded.
  - New code: one `SPECIES` line per bird plus bird labels for BioLingual (`--labelset all`; mammal scores keep the default label set, so they stay comparable).
  - Data: 1,092 clips cut, 935 kept by BioLingual. Train: goose 362, jackdaw 274, crow 149 clips (77 min).
  - One model fine-tuned from ft1 epoch 10 on mammals + birds (2,182 entries), lr 2e-5, 6 epochs, full loss.
  - Evaluated at epochs 3 and 6 on a bird grid (3 species × count 1–4 × near/far × 4 seeds = 96) and on the mammal grid (forgetting check).
  - Zero-shot TangoFlux got plain-English prompts; our models got score tags.
- **Checker ceiling:** BioLingual hears real recordings as the right species in 85 % (goose), 86 % (jackdaw) and 63 % (crow) of cases.

| species | train clips | heard as species: zero-shot | deer/wolf model (no birds) | 6-sp epoch 3 | 6-sp epoch 6 | real recordings (checker ceiling) | count ±1: zero-shot / e3 / e6 |
|---|---|---|---|---|---|---|---|
| canada goose | 362 | 19 % | 3 % | 56 % | 66 % | 85 % | 69 % / 53 % / 62 % |
| jackdaw | 274 | 0 % | 0 % | 0 % | 12 % | 86 % | 53 % / 78 % / 62 % |
| hooded crow | 149 | 44 % | 72 % | 84 % | 31 % | 63 % | 47 % / 94 % / 59 % |

| deer/wolf metric (same 96-clip grid) | deer/wolf model (ft1 e10) | 6-sp epoch 3 | 6-sp epoch 6 |
|---|---|---|---|
| roe deer heard as roe deer | 56 % | 89 % | 82 % |
| roe deer count exact | 35 % | 43 % | 8 % |
| roe deer count ±1 | 76 % | 81 % | 38 % |
| roe deer count corr | 0.62 | 0.62 | 0.49 |
| wolf heard as wolf | 100 % | 100 % | 100 % |
| wolf count ±1 | 96 % | 79 % | 83 % |
| val_masked on mammal val set | 1.012 | – | 1.006 |

| stage | minutes |
|---|---|
| Download 750 recordings from iNaturalist (3 species, open licences) | 8.2 |
| Find calls, cut clips, compute descriptors | 0.6 |
| Independent species check (BioLingual) + auto-captions | 0.8 |
| Fine-tune one 6-species model (6 epochs, 1 H100) | 32.8 |
| Evaluate (generate 192 clips + score) | 7.4 |
| **total** | **50** |

- **Reading:**
  - **Goose is learned:** 19 → 56–66 %.
  - **Crow is learned at epoch 3** (44 → 84 %, above the checker's real-recording rate), but has fallen to 31 % by epoch 6. With n = 32 per species the SE is about ±9 points, so the swing is real.
  - **Jackdaw is not learned** (0 → 0–12 %), although real jackdaws score 86 %. Their short, overlapping "chak" calls in flocks may be too hard for the energy detector and captions.
  - **No forgetting at epoch 3; the deer even improved:** roe species 56 → 89 %, count ±1 76 → 81 %, count correlation equal (0.62). Wolf counting is worse (96 → 79 %).
  - **Epoch 6 broke roe-deer counting** (±1 38 %, barks spread to ~3.8 s apart). Multi-species training needs balancing or early stopping.
  - **Confound:** the 6-species model also had 3 more epochs on the mammal data, so its deer gain isn't purely caused by adding birds.
- **Cost:** 50 min wall clock from download to the 6-epoch model. The epoch-3 model was ready after about 25 min (the GPU was shared with the baseline generation for the first 12 min). Roughly 1 GPU-hour in total, including evaluation.
- **Decision:** the packs and listening test stay on ft1 epoch 10, which is characterised by humans as well. The 6-species epoch-3 model is our best roe-deer model by the automatic metrics and a candidate for the next pack.

## Listening test (v2: 7 named pairs, background matched; analysed Sat 13:45)
- **Design:**
  - 7 pairs per listener: roe deer ×2, red deer, wolf, Canada goose, jackdaw, hooded crow, each drawn from a pool of 21 pairs.
  - Each pair is one held-out real recording and one AI clip. The AI clips are the ones our checker rated best per species: deer and wolf from ft1 e10, birds from the 6-species epoch-3 model.
  - The AI clip's background is replaced by real ambience from another recording and calibrated to its partner's level (max difference 0.6 dB).
  - The animal is named on each pair. After 12:43 the answer is revealed after each pair. `Code/study/make_study_v2.py`, `Code/eval/analyze_study.py`, `Code/eval/plot_listening.py`.
- **Result:** 11 listeners (6 did all 7 pairs; 3 experts), 54 pairs. Listeners picked the real recording in **48 % (26/54), 95 % CI 35–61 %, p = 0.89 vs 50 %**, i.e. chance level.
  - Listeners who finished all 7 pairs: 52 % (22/42).
  - Experts 44 % (8/18), others 50 % (18/36).
  - Reference: v1 pilot, zero-shot clips without background matching, 100 % (10/10, 1 listener).
- **Per species:** roe deer 54 % (7/13), red deer 50 % (4/8), wolf 25 % (2/8: the AI was picked as real more often), goose 71 % (5/7, the easiest to spot), crow 50 % (4/8), jackdaw 40 % (4/10).
- **Other checks:**
  - Confidence: "guessing" in 36 of 52 answers, and "fairly sure" answers were not more accurate (43 %).
  - Possible learning from the reveal: trials 1–3 44 %, trials 4–7 52%. Sessions with the reveal 52 % vs 36 % without. Both differences are within noise.
  - Position: A was chosen 39 % of the time, A was real 35 % of the time.
- **Reading:** with the background matched, people can't tell our calls from real ones at this sample size. We can rule out that listeners spot them reliably (more than ~61 % correct).
  - Humans aren't species experts: our jackdaw fooled them although BioLingual says it isn't a jackdaw.
  - So humans are a realism check, not a validity check; the decisive judges are the animals (field trial).
- **Caveats:** small n; AI clips were the checker's best per species (a best case); short 3–6 s clips at 22 kHz; we can't verify that listeners were independent (team members may be included).

## Decisions / notes
- Sat 10:40: no CPU VM. The listening test stays on the GPU VM, which runs the bird test anyway; answers commit to HF every minute. Preference tuning (DPO) dropped for time.
- Stable Audio Open was not used: its weights are gated behind accepting Stability's terms, which we don't do on the team's behalf. TangoFlux ships the same VAE.
- One listening-test session (13 answers, zero-shot-only stimuli) came in before the v1 stimuli went live at 03:30. It's probably a team test. Flag it in the analysis.
