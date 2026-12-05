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
- Results: pending.

## Inference settings
- 50 steps, CFG 4.5. Not tuned yet.

## Decisions / notes
- Stable Audio Open was not used: its weights are gated behind accepting Stability's terms, which we don't do on the team's behalf. TangoFlux ships the same VAE.
- One listening-test session (13 answers, zero-shot-only stimuli) came in before the v1 stimuli went live at 03:30. It's probably a team test. Flag it in the analysis.
