# Overnight plan: samples for Flox by Saturday morning (written Sat 01:50)

**Goal:** by about 09:00, Flox gets a folder of clearly labelled **synthetic** moose / deer / bear sounds to try on their real setups. By 16:00 we submit a deck, video and prototype with a controllability result and a small real-vs-generated listening study.

## Three tracks in parallel
### A. Zero-shot samples, the safety net and our baseline (start now, ~1.5 h)
1. Install TangoFlux in its **own** environment, so the shared `.venv` doesn't break.
   - Run on the Nebius H100, or on the M3 for inference only (515M params should fit; MPS support untested).
2. Prompt grid: species × call × structure × distance, 4 seeds each. Examples:
   - `a roe deer barking three times in a quiet forest at dawn, close`
   - `a moose cow calling, long nasal moan, distant`
   - `a grizzly bear huffing and jaw popping, close`
3. Filter: an automatic species score (BioLingual/AVEX) plus listening by a team member. Keep the best 3–5 per species and call.
4. Export: 44.1 kHz mono WAV, loudness-normalised, 5–20 s.
   - Filename: `SYNTHETIC_<species>_<call>_<id>.wav`.
   - Include a `README.txt` with the prompt, seed, model and license note.

### B. Fine-tune for controllability, the actual contribution (02:30–07:30)
1. **Clips:**
   - iNat (downloading now): roe deer, red deer, wapiti, white-tailed, fallow, moose, bears, boar.
   - NPS Yellowstone (public domain): grizzly, elk.
   - Segment with `segment_calls.py`. For roe deer, add a bark-vs-other filter on AVEX embeddings to remove birdsong. Optional denoising (BirdDiff idea).
2. **Captions:**
   - Auto-generated score-style captions, e.g. `species: roe deer | call: bark | count: 3 | interval: 2.5 s | distance: near | background: birds`.
   - Use BeVo's caption-dropout mix so species-only prompts also work.
3. **Training:** TangoFlux `train.py`, lr 1e-5, start from the pretrained checkpoint, ~2–3 h on 1× H100. Check samples every epoch block.
4. **Morning test:**
   - Prompt grid over count 1–5 × interval × distance.
   - Re-detect barks in the output to build the controllability matrix (requested vs measured).

### C. Listening study page (build while B trains)
- **Design** (adapted from WhAM's expert perceptual test; BeVo had none):
  - **2AFC:** "Which of these two is the real recording?" Pairs are matched by species and call type.
  - **Realism:** rate each clip 1–5.
  - **Species ID:** "Which animal is this?" (multiple choice).
  - 12 pairs per listener (~5 min), randomised order and side.
- **Listeners:**
  - Event attendees on Saturday morning, aiming for 15–25.
  - The Flox team as "expert" listeners, reported separately.
- **Analysis:**
  - Real-vs-fake accuracy with a binomial 95% CI. 50% means humans can't tell them apart.
  - Realism scores, real vs generated.
  - Species-ID accuracy, real vs generated.
- **Caveat for the deck:** humans are not deer. The real test is the **animal's response** in Flox client trials (flight or orientation response, latency, and habituation over repeated playback, generated vs real vs control noise). That trial is future work.

## Labelling and ethics
- Every generated file is labelled SYNTHETIC in its name, its metadata, the study page, the deck and the video.
- Real clips used in the study keep their attribution (from `metadata.csv`).
- **Licenses:** TangoFlux weights and most training audio are non-commercial. Hackathon research is fine. Flox should treat client trials as a research pilot and check the licenses before any product use.
- Playing synthetic alarm or threat sounds to wild animals near infrastructure is Flox's domain and permit responsibility. We hand over files, not a deployment.

## Suggested split (4 people)
1. **Compute + Track A:** Nebius VM, zero-shot samples.
2. **Data + captions for Track B:** segmentation, bark filter, JSON.
3. **Training + controllability evaluation.**
4. **Listening study page + deck/video skeleton.**
