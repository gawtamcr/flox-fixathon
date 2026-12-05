# Deck outline (Google Slides): draft

**Audience:** the Physical AI jury. They judge **after the event, from the deck and video only**, on:
- A. Problem
- B. Solution & AI
- C. Impact & path forward
- D. Team & submission

Each slide gets one message. Numbers marked **[final]** get updated from `Files/experiments.md` before submitting.

---

**1. Title**
*What did the fox say?* Prompt-controllable, never-repeating animal calls for wildlife deterrence.
- Norrsken Fixathon 2026 · Physical AI · Flox track C · team names
- Visual: a spectrogram of a generated roe deer bark series, labelled SYNTHETIC.

**2. Problem (A)**
- **72,320 wildlife collisions** on Swedish roads in 2025, about 200 a day. **69% involve roe deer.** Collisions are up 59% since 2015.
- Sound deterrents work at first, then **animals habituate**:
  - Fallow deer stopped reacting to repeated roadside sounds within 10 nights.
  - Elk and deer habituated to stationary deterrents within 6 weeks.
  - The same study found that irregular exposure slows habituation.
- A fixed library of recordings is exactly what animals learn to ignore. And mammal recordings are scarce: there are **19** open moose recordings on iNaturalist.

**3. Insight (A→B)**
- **Same meaning, new sound every time.** A generative model can produce endless *variants* of a species' own signal.
- It's **steerable by prompt:** how many calls, how fast, how near.
- Flox's question: *can a prompt reliably steer the sound?* → we measure it.

**4. Solution: how it works (B)**
- Pipeline diagram:
  1. 1,100 open iNaturalist recordings
  2. Call detection
  3. Independent species filter (BioLingual)
  4. **Score-tag captions** derived from the audio itself
  5. Fine-tuned text-to-audio flow model (TangoFlux)
  6. Prompt → new SYNTHETIC variant
- Tag example: `roe deer | alarm bark | count: 3 | interval: 2.0 s | distance: near`
- Non-anthropocentric: the units are the animal's own call events (count, timing, distance), not human words. This is the brief's "tags / musical notes".

**5. Controllability: does the prompt steer the sound? (B)**
- Count matrices side by side, zero-shot vs fine-tuned ([Files/figures/](figures/)).
- Headline numbers (roe deer):

| metric | zero-shot | fine-tuned **[final]** |
|---|---|---|
| species heard as roe deer | 0% (dog barks) | 56% (epoch 10) [final] |
| bark count within ±1 | [final] | [final] |
| interval followed | no | [final: composed-clip run] |

- Honest limits:
  - The interval and distance tags are only partially followed.
  - Red deer gets confused with roe deer (small data).
  - Counts are measured with an energy detector.

**6. Realism: can people tell? (B)**
- Listening test: N listeners, including Flox staff ([final]).
  - % picking the real clip in real-vs-generated pairs, with a 95% CI. 50% means indistinguishable.
  - Realism scores out of 5.
  - Zero-shot vs fine-tuned.
- Caveat: humans aren't deer. The animal test is the next step (slide 8).

**7. Anti-habituation: variation without losing identity (B)**
- **Variation:** generated variants of one prompt differ as much as different real recordings do [final: within-prompt vs real-real distance].
- **No copying:** generated clips are no closer to training clips than held-out real clips are (nearest-neighbour check).
- **Identity:** the independent model still hears the right species.

**8. Impact & path forward (C)**
- **Field trial protocol with Flox** (pack + README delivered):
  - Conditions: one fixed real recording vs rotating generated variants vs control noise.
  - Measured as response decay over repeated nights.
- **Extend to Flox's species:** moose, wild boar, bears, starting from Flox's own recordings (open data is too thin).
- **Bioacoustics:** controllable synthetic calls to augment detectors for rare call types. Always labelled synthetic, never as real observations.
- **Edge:** a small model or a pre-generated variant bank on Flox devices.

**9. Responsible AI**
- Every generated file is named `SYNTHETIC_*`, flagged in metadata, and never presented as a real observation.
- Data is open-licensed and credited (CC0/BY/BY-NC), with no-derivatives recordings excluded. The model license is non-commercial research, so a client trial counts as a research pilot.
- Playing threat or alarm calls to wildlife is a welfare question. It belongs in field trials under Flox's permits, with monitoring.

**10. Team & links (D)**
- Team, roles.
- Links:
  - GitHub: https://github.com/gawtamcr/flox-fixathon
  - Sample gallery: https://huggingface.co/datasets/Gawtam/fixathon
  - Listening test: [link]
- Credits: iNaturalist recordists, NPS Yellowstone Sound Library, TangoFlux (declare-lab, "Powered by Stability AI"), BioLingual. Inspired by BeVo (arXiv 2610.16382).

---
**Sources for slide 2:**
- [NVR via TT, 2026](https://via.tt.se/pressmeddelande/4558558/rekordmanga-viltolyckor-vildsvin-fortsatter-oka?lang=sv)
- [Trafikanalys, Vägtrafikskador 2025](https://www.trafa.se/globalassets/statistik/vagtrafik/vagtrafikskador/2025/vagtrafikskador-2025.pdf)
- [Ujvári et al. 2004, Wildlife Biology](https://bioone.org/journals/wildlife-biology/volume-10/issue-2/wlb.2004.011/Effectiveness-of-acoustic-road-markings-in-reducing-deer-vehicle-collisions/10.2981/wlb.2004.011.full)
- [Elk and deer habituate to stationary deterrents, 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12243069/)
- [Non-habituating configurable deterrent, arXiv 2205.11514](https://arxiv.org/pdf/2205.11514)
