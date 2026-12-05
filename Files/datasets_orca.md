# Orca / killer whale (Orcinus orca) dataset scout report (checked 2026-12-04)

Status legend: ✅ verified at source (size/license confirmed) · 🟢 exists, needs registration/request or partly unverified · ⚪ only mentioned · ❌ dead.
Nothing large was downloaded. `Annotations.csv` of DCLDE (50.5 MB) was streamed to the scratchpad only for counting.

## 1. TL;DR (top 3 for today)

1. **Zenodo 15390884, "Audio clips of Orca and non-orca sounds" (SRKW)**. Ready-made 3 s clips (9,600), 64 kHz, CC-BY-4.0, only 3.5 GB. Folders `srkw/`, `hb/`, `neg/`. This is the fastest clean source of orca-call clips (no call-type labels, just orca vs. not). First step: `python Code/data/download.py` does not cover it, so run `curl -L -O https://zenodo.org/records/15390884/files/data.zip` (3.49 GB).
2. **NOAA/DCLDE killer-whale set (Scientific Data 2025, doi 10.1038/s41597-025-05281-5), on public GCS `gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/`**. Largest labelled source: ~225k annotations, **ecotype labels (SRKW / NRKW / TKW / OKW / SAR)**, per-call time and freq boxes. Pick ONE provider subfolder, e.g. `orcasound` (5.8 GB, 687 wav, call-level SRKW). First step: `curl -O https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/Annotations.csv` (50 MB), then `gsutil -m cp -r gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/orcasound .` (or the storage.googleapis.com HTTP URLs).
3. **Zenodo 7706395 (Gulf of Alaska call examples, CC0, 140 MB)** plus **Zenodo 4996664 (Bremer Canyon, Australia, 9 call types, CC0, 68 MB)** and **Zenodo 7657352 (Skjervøy, Norway, CC-BY-4.0, 67 GB hdf5, probably too big; see notes)**. Small, instantly downloadable, with ecotype or call-type grouping. First step: `curl -L -O https://zenodo.org/records/7706395/files/Possible_Resident.zip`.

**Honest verdict on control tags:** the discrete-call-type catalogues (N1–N47, S1–S44, Iceland's 91 categories) exist as papers and as a listening website, but **I found no bulk-downloadable audio with N/S call-type labels**. Best usable tags are **ecotype/population** (DCLDE, GoA), **9 Bremer call types**, and **call vs. whistle vs. click** type if we derive it ourselves.

## 2. Summary table

Scores: Control labels / Quantity / Quality / Effort / License (1–5).

| Dataset | Status | Size | License | Labels | SR | Fit (C/Q/Q/E/L) | Link |
|---|---|---|---|---|---|---|---|
| SRKW orca vs non-orca clips (Zenodo 15390884) | ✅ | 3.49 GB (data.zip) + 0.1 MB code | CC-BY-4.0 | folder: srkw / hb (humpback) / neg; 9,600 x 3 s | 64 kHz | 2/4/3/5/5 | https://zenodo.org/records/15390884 |
| DCLDE killer whales (NOAA GCS) | ✅ listing + annotations; audio not downloaded | ~1.57 TB total (see per-provider sizes); `Annotations.csv` 50.5 MB | `CC-BY-4.0.txt` in bucket (but the file text opens "Attribution-ShareAlike 4.0"; Sci. Data paper page says CC-BY-NC-ND per Crossref; **unclear, treat as non-commercial**) | Per-annotation ecotype (SRKW/NRKW/TKW/OKW/SAR), call vs. detection, low/high freq box, provider | mixed (wav/flac, rates vary, not checked) | 4/5/3/3/3 | https://doi.org/10.25921/15ey-mh50 |
| Gulf of Alaska call examples (Zenodo 7706395) | ✅ | 140 MB (zips: Offshore 7 MB, GoA_Transient 15 MB, Unknown 45 MB, Possible_Resident 74 MB) | CC0 | grouped by ecotype via call catalogues | unknown (README not fully read) | 3/3/3/5/5 | https://zenodo.org/records/7706395 |
| Bremer Canyon, W. Australia (Zenodo 4996664) | ✅ | 67.5 MB | CC0 | 142 analysed whistles/burst-pulse calls in **9 call types**; 2,376 calls detected; clicks present | unknown | 4/2/3/5/5 | https://zenodo.org/records/4996664 |
| Skjervøy, N. Norway "Orcalize" (Zenodo 7657352) 🇳🇴 | ✅ | **67.2 GB**, 16 hdf5 files, 7 h 37 min | CC-BY-4.0 | none per call; 4-channel tetrahedral hydrophone, 20 Hz–60 kHz; killer whale + humpback mixed | high (60 kHz band) | 1/3/4/1/5 | https://zenodo.org/records/7657352 |
| Prince Edward Is. (Zenodo 8353480) | ✅ | one 161 MB wav + 2.4 MB csv | CC-BY-4.0 | hourly call presence (csv) | unknown | 1/2/3/4/5 | https://zenodo.org/records/8353480 |
| Orcasound on AWS Open Data | ✅ registry page | live HLS stream bucket + archive; total size unknown | CC-BY-NC-SA-4.0 | annotated bouts (growing), calls/clicks/whistles | lossy/lossless HLS | 2/5/3/2/3 | https://registry.opendata.aws/orcasound/ |
| DORI-Orcasound (HF DORI-SRKW/DORI-Orcasound) | ✅ listing | 1,000 flac in `data/`, 4.44 GB | CC-BY-NC-SA-4.0 | `DORI.csv` (git-lfs pointer, content not read), positive-unlabelled curated SRKW | flac, unknown | 1/4/3/4/3 | https://huggingface.co/datasets/DORI-SRKW/DORI-Orcasound |
| orcasound_hackathon2024 (HF) | ✅ listing | 10k–100k files (card), size not computed | CC-BY-NC-SA-4.0 | `metadata.csv`: split, mammal_present, species (orca etc.) | flac | 1/4/3/4/3 | https://huggingface.co/datasets/DORI-SRKW/orcasound_hackathon2024 |
| Gwaii Haanas, BC (Dryad mgqnk99fd) | ✅ | ~1.8 MB | CC0 | wav clips of calls shown in paper's spectrogram figures, population diversity | unknown | 3/1/3/5/5 | https://datadryad.org/dataset/doi:10.5061/dryad.mgqnk99fd |
| Perch-hoplite-orcas-MBNMS (Zenodo 22662514) | ✅ | 9 MB | Apache-2.0 | 1,406 expert-confirmed Bigg's (transient) annotations, MBARI MARS hydrophone (audio not included; archive is on AWS) | n/a | 2/2/-/3/5 | https://zenodo.org/records/22662514 |
| Orchive (OrcaLab, northern residents) | ⚪ | ~20,000 h; a 2014 post said >9 TB | unknown | ~17,000 annotations (2014 claim) | 44.1 kHz | 3/5/3/1/? | data.orchive.net did not resolve today |
| SFU Ford/Deecke/Pilkington Orca Call Catalogue | 🟢 website only | ~3 listening pages of items | **licence page exists (https://orca.research.sfu.ca/call-library/license.html), terms not extracted** | clan, pod, call name (N/S types) | unknown | 5/1/4/3/? | https://orca.research.sfu.ca/call-library/home.html |

DCLDE per-provider sizes (summed via bucket API): dfo_crp 33.4 GB / 9,374 flac (detection-level, mostly unlabeled ecotype); dfo_wdlp 146.2 GB; onc 71.0 GB; **orcasound 5.8 GB**; scripps 46.3 GB; **simres 5.9 GB (143 flac)**; **smru 4.4 GB**; uaf 1,148 GB (skip); vfpa 155.3 GB.

## 3. Per-dataset notes

**Zenodo 15390884** (API verified). Companion to Ecological Informatics 2025, doi 10.1016/j.ecoinf.2025.103297. Hydrophone off San Juan Island, 3 s clips at 64 kHz. Per-folder counts not checked (zip not opened). 64 kHz means calls up to ~30 kHz are retained, so a 24 kHz codec would lose upper harmonics and clicks.

**DCLDE killer whale set** (bucket API and `Annotations.csv` parsed). Columns: Soundfile, Dataset, LowFreqHz, HighFreqHz, FileBeginSec, FileEndSec, UTC, ClassSpecies (HW 124,977, KW 59,107, UndBio 11,821, AB 11,669), KW, KW_certain, Ecotype, Provider, AnnotationLevel (Call / Detection / File), FilePath. Largest ecotype counts with `KW=1`: SAR (Southern Alaska Resident) 8,078+; NRKW 8,057 (detection level); TKW 7,643 (detection) + 2,207 (SIO calls) + 1,212 (UAF); SRKW 6,858 (JASCO_VFPA) + 6,620 + 3,418 (SIMRES) + 1,730 (OrcaSound) + 760 (SMRU); OKW 1,203+823+347+325. Call-level providers give cut-clip boundaries; **no discrete call-type (N/S) column**. The dataset was renamed from 2026 to 2027 (the old `dclde/2026/` path is empty; use `dclde/2027/dclde_2027_killer_whales/`). Sources: https://storage.googleapis.com/storage/v1/b/noaa-passive-bioacoustic/o?prefix=dclde/2027/dclde_2027_killer_whales/ and https://catalog.data.gov/dataset/dclde-2026-killer-whale-orcinus-orca-ecotype-and-other-species-annotations-for-the-detecti-2026 (search result; page timed out when fetched). **License is ambiguous** (bucket file name says CC-BY-4.0 but text begins "Attribution-ShareAlike 4.0"; Crossref lists CC-BY-NC-ND for the paper), so cite and keep non-commercial.

**Gulf of Alaska examples** (7706395): README lists recorders 2011–2019; grouping uses established ecotype call catalogues. Gives small, ecotype-labelled call examples. Contains contact emails in the README; ignore.

**Bremer Canyon** (4996664): burst-pulse calls 0.6–29 kHz fundamentals, 0.05–11.3 s long; the nine "BC call types" are a ready control vocabulary, but only 142 good calls.

**Skjervøy Norway** (7657352): 62.8 GB per the description (67.2 GB total with files). Unlabelled, mixes orca with humpback; HDF5. Only useful for call-mining; too big for today unless one file (e.g. `2023-01-06--08-46-51--00-14-38.hdf5`, 2.1 GB) is sampled. Related Norwegian record 7657351 returned non-JSON from the API (unverified). The only Norwegian-water data found.

**Orcasound** (AWS registry page): CC-BY-NC-SA-4.0, `aws s3 ls --no-sign-request s3://streaming-orcasound-net`, no account needed. The Orcasound hackathon and DORI HF sets above are derived curated subsets.

**Orchive**: the 2014-era post states WAV at 44.1 kHz available from data.orchive.net; today neither data.orchive.net nor orchive.org resolved from here. Treat as unavailable.

**SFU call catalogue**: a browsable site sorted by Clan / Pod / Call Name, with audio and spectrograms, built by Ford, Deecke, Pilkington. The index has JS-driven items; no direct download links or API found. Terms in license.html were not read. A request to the authors for the audio is the route to true N/S labels.

## 4. Label vocabulary (usable as control tags)

- **Ecotype/population:** SRKW (Southern Resident), NRKW (Northern Resident), SAR (Southern Alaska Resident), TKW (Bigg's/transient), OKW (offshore); DCLDE `Ecotype` column.
- **Call vs. detection granularity** (DCLDE `AnnotationLevel`), plus **signal class** (KW, HW humpback, AB abiotic, UndBio) for negatives and mixing.
- **Frequency box** (LowFreqHz/HighFreqHz) per annotation: usable as a numeric control tag (bandwidth).
- **Bremer Canyon "BC" call types** (9 types) from 4996664.
- **Pod/clan/call name** (J/K/L pods; N1–N47, S1–S44 style names) only through the SFU catalogue website (not bulk-downloadable) and the Iceland call-type repertoire paper (91 categories; Zenodo 20399703 holds only the paper PDF, 2.2 MB, CC-BY-NC).
- **Derived by us:** whistle / pulsed call / click class, duration, F0 contour, inter-call interval.
- Location/provider (Salish Sea, Gulf of Alaska, Haida Gwaii, Monterey, Skjervøy, Australia) as context tags.

## 5. Gaps and risks

- **No bulk call-type (N/S) labelled audio found.** Biggest gap for the "call type" tag. Mitigation: use ecotype tags plus cluster our own call types (e.g. embeddings of clips) and name them as unsupervised.
- **Echolocation clicks and whistles with labels:** nothing found with labels; they sit in unlabeled hydrophone audio. Clicks have energy above 24 kHz (lost by a 24 kHz codec), 64 kHz clips preserve more.
- **Bandwidth:** orca calls are ~0.5–12 kHz fundamental with harmonics to 30+ kHz; a 24 kHz codec drops upper harmonics (not the fundamentals). Pick 44.1 or 48 kHz if the model allows.
- **Licenses:** DCLDE ambiguous (see above), Orcasound and DORI are CC-BY-NC-SA (share-alike on derivatives), the clips set is CC-BY-4.0 (attribution). OK for a prototype; keep attribution.
- **Noise:** hydrophone data has vessel noise and mixed species; the DCLDE annotations with `KW=1` plus `KW_certain` help but many "NA" ecotype rows exist (e.g. 141k DFO_CRP detection rows with no ecotype and KW=0).
- **Size:** most DCLDE providers are 30–1,150 GB, so use only `orcasound`, `simres`, or `smru`, and cut calls by the annotation box.
- Nordic/Norwegian: only Skjervøy Zenodo 7657352 (unlabelled, 67 GB). Iceland's call catalogue (Selbmann 2023) audio is not openly deposited as far as I found.

## 6. Prior art (generative work on orca calls)

- Bergler et al., ORCA-WHISPER, Interspeech 2022 (https://www.isca-archive.org/interspeech_2022/bergler22_interspeech.html): GAN trained on killer-whale call data, used to augment orca/noise segmentation. Not a controllable model; code/audio availability not verified.
- Padovese et al., arXiv 2511.21872 (Nov 2025): VAE / GAN / diffusion augmentation on SRKW recordings, diffusion best recall 0.87; preprint, augmentation not generation-for-control.
- WhAM (arXiv 2512.02206): sperm-whale generator fine-tuned from VampNet, the closest template for our approach (not orca).
- "ORCA: AI-Driven Closed-Loop..." (Zenodo 20130117) is a dog-bark ESC-50 project despite the name; irrelevant.

## 7. Searched but rejected

- Zenodo "killer whale"/"orca calls"/"Orcinus orca": most hits are paper figures, taxonomy, genetics or diet data (no audio).
- HF `Open-Orca/*` and other "orca" LLM datasets (OpenOrca): unrelated; `Liana/humpbacks-orcasound-*`: humpback only; `mlnomad/imnet1k_killer_whale...`: images.
- Zenodo 4565613 "Orcas recording with tetrahedron": 0 files listed.
- Zenodo 20398885 (Palmero 2023 cross-correlation): 0 files; 20416858 (Iceland occurrence): PDF only.
- Zenodo 24555518 Southern Ocean multispecies detector: model code, orca as one of 11 classes, no audio.
- iNaturalist API: only **7** orca observations with sound (https://api.inaturalist.org/v1/observations?taxon_name=Orcinus%20orca&sounds=true), not useful. Not rechecked in iNatSounds or FASD13; FASD13's list has no orca (humpback, right whale only).
- Macaulay Library, Watkins Marine Mammal Database: not opened (time); Watkins has orca clips but is likely small and per-species labelled, worth a quick check if the team wants a no-dependency source.
