# What did the fox say? Pitch & value proposition (starter kit)

**For:** the business and UI-design teammates. Use this to build the deck story, the demo screens and the voiceover.
**Status (Sat 11:45):** prototype works. Numbers below are measured; anything marked *pending* isn't measured yet. Don't round it up.

---

## 1. One-liners (pick one, then test it out loud)
- **"Never the same scare twice."** AI-generated animal calls that wildlife can't get used to.
- **"A text prompt that speaks deer."** Type how many alarm barks, how fast and how close, and get a new, realistic call every time.
- **"Endless, steerable animal signals for keeping wildlife off roads, rails and runways."**

## 2. Elevator pitch (~30 s)
> Every day about 200 animals are hit on Swedish roads, most of them roe deer. Sound deterrents work at first, but animals learn to ignore a sound they hear every night. We built a generative model that speaks the animals' own language: from a simple prompt, like "roe deer, alarm bark, three barks, close by", it creates a new, realistic variant each time. Flox can rotate an endless supply of signals instead of a few looped recordings. We measured that the prompt really steers the sound, and we're testing whether people can tell it from real recordings.

## 3. The problem (customer pain)
| Who hurts | Pain | Evidence |
|---|---|---|
| Road & rail operators, drivers, insurers | Wildlife collisions: damage, injuries, train delays | **72,320** wildlife collisions on Swedish roads in 2025 (~200/day), **69% roe deer**; +59% since 2015 (NVR / Trafikanalys) |
| Airports, farms | Wildlife on runways and crops | Bird and deer strikes, crop losses (add numbers if you use this angle) |
| Deterrent providers (e.g. **Flox**) | **Habituation**: animals stop reacting to repeated sounds | Fallow deer stopped responding to roadside sounds within **10 nights**. Elk and deer habituated to fixed deterrents within **6 weeks**. Irregular exposure slows it down. |
| Bioacoustics / AI teams | Too few recordings of rare species and call types | Only **19** open moose recordings on iNaturalist |

**Core insight:** the weakness of today's sound deterrents isn't volume or tech. It's **repetition**. A small library of recordings is a pattern, and animals learn patterns.

## 4. Our solution
A **controllable animal-call generator**:
- **Input:** a prompt made of the animal's own "score": species · call type · number of calls · tempo · distance.
  - Example: `roe deer | alarm bark | count: 3 | interval: 2.0 s | distance: near`
- **Output:** a brand-new, realistic audio clip. The same prompt gives a different variant every time.
- **Plain-language how:** we took ~1,100 open field recordings (wolf, roe deer, red deer), automatically found the calls, labelled them by counting and timing them, and fine-tuned an open text-to-audio AI model on them.
- **Why "tags, not words"?** The challenge asks us to avoid human-centred representations. Our control language is built from the animal's own call structure (counts, timing, distance), not from human words for sounds.

## 5. Value proposition

**For Flox (B2B partner / customer):**
- **Beats habituation:** unlimited rotation of realistic variants instead of looping 5 recordings.
- **Steerable intensity:** "1 distant bark" (gentle nudge) up to "5 close barks" (urgent alarm), so the response can escalate as an animal gets closer to the track or road.
- **Species-specific signals** for each problem animal, starting from the species Flox already works with.
- **Fills data gaps:** synthetic, clearly labelled calls to help train Flox's detectors where real recordings are rare.

**For Flox's clients (road, rail, airport, farm):** fewer collisions and incursions, without fences or harm to animals, and without a deterrent that "wears out".

**Value Proposition Canvas, short version:**

| Customer jobs | Pains | Gains | Our pain relievers / gain creators |
|---|---|---|---|
| Keep animals off infrastructure safely | Habituation; costly fences; harm to animals | Lasting effect; humane; measurable | Never-repeating variants; prompt-steerable intensity; independent quality checks |

## 6. Proof so far (honest numbers, Sat morning)
Measured on 96 generated clips per model, using an **independent** animal-sound AI as the judge:

| | Before (off-the-shelf AI) | After (our fine-tuned model) |
|---|---|---|
| "Roe deer" prompts that actually sound like roe deer | **0%** (they sounded like dogs) | **56%** |
| Number of barks within ±1 of what was asked | 58% | **76%** |
| "Wolf" prompts that sound like wolves | 88% | **100%** |
| Variation between versions of the same prompt | — | about **2/3 of the difference between two real recordings**, so genuinely new sounds, not copies |

**New since 09:00 (Sat):**
- **Sounds like it was recorded in the field.** We lay the generated calls into real field ambience, at the background level real recordings have. Measured against real recordings (how far calls stand out of the background / how "hissy" the background is):
  - Roe deer: real 25 dB / 1.1 kHz, ours with ambience 23 dB / 1.2 kHz. Before the fix: 24 dB / 2.4 kHz.
  - Wolf: real 14 dB / 0.8 kHz, ours 15 dB / 0.7 kHz.
  - The independent checker still recognises the species, slightly more often than before.
  - Figure: `Files/figures/acoustics_real_vs_gen.png`. The calls are still SYNTHETIC; only the background is real (credited).
- **Tempo, partly:** saying "tempo: slow" vs "tempo: fast" gives barks 2.05 s vs 1.67 s apart. Numbers like "interval: 2 s" are ignored. That model counts barks less accurately, so it's a promising direction, not our final model.
- **Scales to new species in under an hour:** we added 3 airport / bird-strike birds (Canada goose, jackdaw, hooded crow). From download to a trained 6-species model took 50 minutes on one GPU, with one config line per species.
  - **Honest result** (best checkpoint, epoch 3): goose learned (heard as goose 19% → 56%), crow learned (44% → 84%), jackdaw not (0% → 0%), even though the checker recognises 86% of real jackdaw recordings.
  - **Adding birds didn't hurt the deer.** The 6-species model sounds *more* like roe deer (56% → 89%) and counts barks as well (±1: 76% → 81%); wolf counting is somewhat worse (96% → 79%). Training twice as long broke deer counting (38%), so multi-species training needs balancing. That's a next step.
- **Flox pack v2** (`flox_pack_v2.zip`): the same calls, plus a real-ambience version.

**Listening test (Sat 13:45):** with the background level matched inside each pair, listeners picked the real recording only **48%** of the time (26 of 54 pairs, 11 listeners, 3 experts). That's chance: people couldn't tell ours from real. Off-the-shelf AI clips were spotted every time (10/10). Small sample (95% CI 35–61%), so say "couldn't reliably tell", not "indistinguishable". Figure: `Files/figures/listening_test_v2.png`.

**Still pending / not claimed:**

- Red deer still often sounds like roe deer (too little training data).
- **The real proof is animal behaviour:** a field trial with Flox (protocol below). Not done yet, so don't claim it.

## 7. Why us / why now
- Text-to-audio AI only just became good and open enough to fine-tune overnight on one GPU.
- Recent research (BeVo, Oct 2026) shows behaviour-conditioned animal sound generation is possible for zoo and lab species. We apply it to **wild species from citizen-science data**, for a **deployment use case**, with **measured controllability**.
- Flox already has the hardware, detection and client access. We add the "infinite voice".

## 8. Business model ideas (for discussion, not decided)
1. **Licensing / OEM:** Flox licenses the generator, either on-device or as a pre-generated variant bank, per device per year.
2. **"Signal packs as a service":** subscription sound banks per species and situation (alarm, distress, predator presence), refreshed monthly to stay ahead of habituation.
3. **Data service:** labelled synthetic calls for bioacoustics and AI teams that lack recordings of rare species or call types.

Licensing caveat: the base model and most training data are **non-commercial**. Commercial use needs a commercially licensed base model (or our own) and licensed recordings, for example Flox's own. Put this on the "path forward" slide.

## 9. Go-to-market / path forward
1. **Now:** a pack of synthetic roe deer and wolf calls delivered to Flox for real-setup tests (`flox_pack_v1`).
2. **Field trial (weeks):** a fixed real recording vs our rotating variants vs control noise, at the same sites. Measure how fast the animals' response fades over repeated nights. **This is the key metric:** a slower habituation curve.
3. **Expand species:** moose, wild boar, bears, geese, using Flox's own recordings (open data is too thin for moose and bear).
4. **Edge:** pre-generate variant banks in the cloud, then play and rotate them on devices.

## 10. Responsible AI (jury will look for this)
- Every generated clip is **labelled SYNTHETIC** and never passed off as a real recording or observation.
- Open data, credited per recording. We excluded recordings whose license forbids modification.
- Humane goal: guide animals away instead of fences or lethal outcomes. Playback trials belong under Flox's permits and with monitoring.
- We check generated sounds with an independent model, and against real recordings, not just by ear.

## 11. UI design brief (demo screens)
**Goal:** in the 60-second video and the prototype page, a jury member should get "prompt in → new animal call out, steerable, never the same" within 10 seconds.

**Screens to design (priority order):**
1. **Signal composer** (hero screen)
   - **Species picker:** roe deer · wolf · red deer, with icons.
   - **Call type:** alarm bark / howl / growl.
   - **Steppers or sliders:** number of calls (1–5), tempo (fast/slow, marked "experimental"), distance (near/far).
   - **The prompt as a tag strip:** `roe deer | alarm bark | count: 3 | distance: near`. Show it; it's our "musical score" idea.
   - **Generate button:** shows a **spectrogram** and play button, with a **SYNTHETIC** badge.
   - **"Generate another variant":** stacks variant cards. Same prompt, different sound; this is the anti-habituation moment.
2. **Before / after:** off-the-shelf AI ("sounds like a dog") vs ours vs a real recording. Three audio cards.
3. **Deployment view (concept):** a map pin (road or rail stretch) with a device playlist rotating variants, escalation rules ("animal approaching → closer, more barks") and a habituation chart placeholder labelled "field trial: next step".
4. **Listening test card:** QR code and "Can you tell real from AI?", with results when available.

**Visual language:**
- Calm nature tones (forest green, dusk blue, warm amber for alerts).
- Spectrograms as the signature visual. We have many, in magma colours.
- Always a clear **SYNTHETIC** badge on generated audio and a **REAL** badge on recordings.
- Avoid cartoonish animals. Credible, field-science feel.

**Assets available now:**
- Count-control charts: `Files/figures/ctrl_v0s.png` (before), `Files/figures/ctrl_v1e10s.png` (after)
- Real-recording spectrograms: `Files/figures/roe_deer_sample_montage.png`
- Listening-test QR: `Files/figures/listening_test_qr.png`
- All generated clips with prompts: https://huggingface.co/datasets/Gawtam/fixathon (audio players in the browser)
- Flox pack (best clips): `Dataset/processed/deliveries/flox_pack_v1.zip` (ask Gawtam)
- Code and docs: https://github.com/gawtamcr/flox-fixathon
- **Prototype page (for the jury, stays online):** https://gawtam-fox-prototype.static.hf.space
- Draft deck: `Files/deck/what_did_the_fox_say.pptx` (import into Google Slides)

## 12. Open questions for you to decide
1. Lead the pitch with **Flox-as-customer** (B2B deterrence) or the broader **"AI that speaks animal"** platform story?
2. Which business model goes on the slide: licensing, signal packs, or data service?
3. Team names and roles for the last slide, plus a team photo (optional deliverable).
4. Who records the 60 s voiceover? Draft script: `Files/video_script.md`.
5. Do we show the deployment-view mock-up as "concept", clearly not built?

## Sources
- [NVR via TT (2026): wildlife collisions 2025](https://via.tt.se/pressmeddelande/4558558/rekordmanga-viltolyckor-vildsvin-fortsatter-oka?lang=sv)
- [Trafikanalys: Vägtrafikskador 2025](https://www.trafa.se/globalassets/statistik/vagtrafik/vagtrafikskador/2025/vagtrafikskador-2025.pdf)
- [Ujvári et al. 2004: acoustic road markings, fallow deer habituation](https://bioone.org/journals/wildlife-biology/volume-10/issue-2/wlb.2004.011/Effectiveness-of-acoustic-road-markings-in-reducing-deer-vehicle-collisions/10.2981/wlb.2004.011.full)
- [Elk and deer habituate to stationary deterrents (2025)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12243069/)
- [Non-habituating configurable deterrent (arXiv 2205.11514)](https://arxiv.org/pdf/2205.11514)
- [BeVo, behaviour-conditioned animal vocalisation generation (arXiv 2610.16382)](https://arxiv.org/abs/2610.16382)
