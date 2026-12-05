# Dataset availability report (checked 2026-12-04)

**Status legend:** ✅ = we downloaded files and verified their md5 · 🟢 = metadata/API reachable, nothing downloaded yet · ⚪ = known resource, not checked yet.

Downloads go to `Dataset/raw/<name>/` (git-ignored) through [Code/data/download.py](../Code/data/download.py) (Zenodo/iNat with md5 checks and resume) and [Code/data/inat_fetch.py](../Code/data/inat_fetch.py) (per-species iNaturalist API).

## Summary

| Dataset | Status | Total size | License | What's inside | Labels | Fit for "controllable animal sounds" |
|---|---|---|---|---|---|---|
| **DCASE 2021 Task 5** dev set ([zenodo 4543504](https://zenodo.org/records/4543504)) | ✅ annotations + README | **1.92 GB** (get `Development_Set.zip` only; `_Audio.zip` is the same audio again) | CC-BY-4.0 | 19 long recordings, ~19 h: BirdVox flight calls (11 spp), **spotted hyena**, **jackdaw**, **meerkat**, plus validation HV/PB | Onset/offset events, multi-class POS/NEG/UNK | **Call-type labels** are ready-made control tags: meerkat `CCMK/SNMK/AGGM/SOCM`, hyena `GRN/GIG/SQT`. Small and quick to fetch. Low sample rates (hyena 6 kHz, meerkat 8 kHz). |
| **FASD13** ([zenodo 15843741](https://zenodo.org/records/15843741)), the "FSBSED" link | ✅ `JS.zip`, LICENSE, appendix PDF | **16.06 GB** in 13 per-subset zips (pick and choose) | **Per subset**: CC-BY, CC-BY-SA, CC-BY-NC(-SA), public domain, custom (MS) | 13 taxa: anurans, carrion crow, gunshots, Hawaiian birds, gibbons, humpback, jumping spider, katydid, marmoset, Powdermill birds, ruffed grouse, Rana sierrae, right whale | Onset/offset of the target class (`Starttime,Endtime,Q,Audiofilename`, Q = POS/UNK) | **MS marmoset = call types** (1,369 events, 1.7 h, lab-quality). HW humpback is public domain. Very wide taxonomic spread. HG gibbons is 8 GB of mostly silence (483 events), so skip it unless needed. |
| **WABAD** ([zenodo 17293588](https://zenodo.org/records/17293588)) | ✅ `Pooled annotations.csv`, `Metadata.csv`, README | **21.29 GB** in 72 per-site zips | **CC BY-NC 4.0** per the description (Zenodo metadata says CC-BY-4.0, so treat it as NC) | 5,047 min of soundscapes from 72 sites/29 countries (1 Swedish site), 32–48 kHz mostly | **91,931 boxes**: species, start/end **and low/high frequency**, 1,192 bird species | Clean clip extraction with frequency bounds. Real PAM noise. Strong for European songbirds (chaffinch 3.3k, blackbird 2.3k, nightingale 1.6k…). |
| **iNatSounds 2024** ([github](https://github.com/visipedia/inat_sounds/tree/main/2024)) | ✅ train/val annotation JSON; 🟢 audio | train **81 GB**, val 25 GB, test 27 GB (single tarballs, **no per-species download**) | Non-commercial research/education, **no redistribution**; per-file CC licenses | 230k recordings, 5,569 spp, 22.05 kHz WAV | **Weak**: one species label per file, plus lat/lon/date | Biggest species coverage. Mammals are thin: 3.5k recordings / 26 h total. |
| **iNaturalist API** (live) | ✅ tested (`inat_fetch.py`) | per species, on demand | Per recording (we keep CC0/CC-BY*/CC-BY-NC* only; ~⅓ are "all rights reserved" and get skipped) | Mixed m4a/mp3/wav, converted to WAV via `afconvert`/`ffmpeg` | Species, plus free-text observer notes and some annotations | **~7× more fox audio than iNatSounds**. The way to get specific target species without 81 GB. |

## Per-species availability (key Flox / Nordic candidates)

| Species | iNatSounds 2024 (train+val) | iNat API research-grade obs w/ sound | WABAD boxes |
|---|---|---|---|
| Red fox *Vulpes vulpes* 🦊 | 177 recs / 83 min | **1,217** | – |
| Roe deer *Capreolus capreolus* (top Swedish road-kill species) | 131 / 58 min | **692** | – |
| Red deer *Cervus elaphus* | 34 / 21 min | 214 | – |
| Grey wolf *Canis lupus* | 24 / 21 min | 273 | – |
| Wild boar *Sus scrofa* | 7 / 2 min | 54 | – |
| Moose *Alces alces* 🫎 | **1 / 0 min** | **22** (too few, data-scarce) | – |
| Eurasian lynx *Lynx lynx* | 2 / 2 min | – | – |
| Coyote *Canis latrans* (fox-like, data-rich) | 488 / 249 min | – | – |
| Jackdaw *Coloeus monedula* (airports/cities) | – | 2,129 | 0 (DCASE JD has 355 calls) |
| Canada goose *Branta canadensis* (bird strikes) | 578 / 160 min | 4,042 | 145 |
| Hooded / carrion crow | hooded 301 recs, carrion 272 recs | – | hooded 22, carrion 191 |
| Common crane *Grus grus* | 239 / 91 min | – | 62 |
| European starling | 806 / 301 min | – | 33 |

→ Mammal audio is **scarce**, birds are plentiful. Moose is the most data-starved, which is exactly the "fill gaps where real recordings are rare" story. It is also the hardest to train on.

## Labels that could act as "control" signals
- **Species** (all datasets), plus **taxonomy** from iNat JSON (class → order → family → genus).
- **Call type / context**: DCASE meerkat & hyena, FASD13 marmoset (call type), FASD13 CC (species + life stage), JS spider (sound type).
- **Acoustic descriptors computed by us** (needs no labels): duration, F0 contour/pitch, bandwidth (WABAD gives low/high freq), number of syllables/repetitions, inter-call interval, loudness, plus **musical-note/contour encodings** (what the brief suggests).
- **Free-text** observer notes in iNat API metadata (noisy), and **AnimalSpeak** captions (see below).

## Additional sources (not in the organisers' list)
| Source | Status | Notes |
|---|---|---|
| AnimalSpeak `davidrrobinson/AnimalSpeak` (HF) | 🟢 exists, CC-BY-NC-SA | ~1M animal-audio **captions** (from the BioLingual paper). Captions point at recordings and may not include the audio itself, so check before relying on it. |
| BirdSet `DBD-research-group/BirdSet` (HF) | 🟢 CC-BY-NC | Large bird benchmark, HF `datasets` loader |
| ESC-50 `ashraq/esc50` (HF) | 🟢 | 2,000 × 5 s clips. Animal classes: dog, rooster, pig, cow, frog, cat, hen, insects, sheep, crow. CC-BY-NC. Tiny, good for a quick sanity check. |
| BEANS-Zero / NatureLM-audio-training (ESP, HF) | 🟢 license "other" | Bioacoustic instruction data, includes captions |
| Xeno-canto API v3 | ⚪ needs free API key | Birds (plus some other groups). Recording-level licenses. Huge. |
| Watkins Marine Mammal Sound DB, Macaulay Library, Tierstimmenarchiv | ⚪ | Macaulay has restrictive terms, so skip it for a 24 h build |

## Species deep-dives (dataset-scout reports)
- 🐋 Orca: [datasets_orca.md](datasets_orca.md)
- 🦌 Roe deer: [datasets_roe_deer.md](datasets_roe_deer.md) · feasibility of prompt control: [feasibility_roe_deer.md](feasibility_roe_deer.md)
- Ideas board: [ideas.md](ideas.md)
- 🫎🐻 Moose / bear / other deer sources (NPS public domain, Freesound, Tierstimmenarchiv) and BeVo related work: [related_work.md](related_work.md)

## Practical notes
- **Disk:** about 107 GB free locally. Fetching everything (DCASE + FASD13 + WABAD) is ~39 GB; iNatSounds train alone is 81 GB. **Download selectively.**
- **Sample rates vary from 6 kHz to 192 kHz.** Pick one target SR for the model (e.g. 16/22.05/24 kHz) and resample. Note that a 24 kHz codec cuts everything above 12 kHz, which loses some bird and insect content.
- **Licenses:** almost everything is **non-commercial**. Fine for a hackathon prototype. Keep the `metadata.csv` attribution and credit the sources in the deck.
- **Honesty requirement from the brief:** never present generated audio as real observations. Label synthetic outputs clearly everywhere.
