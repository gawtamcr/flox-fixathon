# Roe deer (Capreolus capreolus; DE Reh; SV rådjur): dataset report (2026-12-04)

## 1. TL;DR
No research dataset of labelled roe deer calls exists openly. The data behind Reby et al. (barking) is not public. The only usable pool is **xeno-canto**, which now holds land mammals. It is small but has call-type tags.

1. **xeno-canto roe deer species page**: 209 foreground recordings (4 h 24 min total, including 124 background-only ones). Call-type tags: 88 "call", 68 "alarm call" (+8 combined), 7 "mating call", 2 "begging call" (fawn). Direct WAV download needs no key: `curl -L -A scout -o XC1107917.wav https://xeno-canto.org/1107917/download`. The listing is at https://xeno-canto.org/species/Capreolus-capreolus. The API v3 needs a key (free with an account, which we must not create for the team). Scrape the species pages (`?pg=1..8`) for metadata instead.
2. **Tierstimmenarchiv (Museum für Naturkunde Berlin, via Deutsche Digitale Bibliothek)**: a few roe deer items with the "Bellen" (bark) call type, adult. Recordist Frommolt. CC BY-NC-SA 4.0. Example: https://www.deutsche-digitale-bibliothek.de/item/QKJZL6JN5JSYVJIZKNMYQCTMRPIYWVB4. Item count is unknown, and there is no bulk download.
3. **iNaturalist / iNatSounds** (team already has). Weak labels only. Use it to add volume to xeno-canto, not as a label source.

**Verdict:** Enough for a few-shot or LoRA proof of concept with 2–4 control tags (alarm bark / generic call / mating / fawn-begging). Not enough for rich control. Realistic clean target audio is about 1–2 h, much of it noisy and field-recorded.

## 2. Summary table

| Dataset | Status | Size | License | Labels | SR | Fit (labels/qty/quality/effort/license) | Link |
|---|---|---|---|---|---|---|---|
| xeno-canto roe deer | ✅ listing and WAV download verified | 209 fg + 124 bg recs, 4:24:29 total (fg minutes below); one file ~15 MB for 1:18 | Per recording. Of 209 listed: 156 CC BY-NC-SA 4.0, 47 CC BY-NC-ND 4.0, 1 CC BY-NC 4.0, 2 CC BY-SA 4.0, 3 CC0 (counted from page HTML; verify per file) | Weak, file-level call type + recordist remarks (some mention age e.g. "1–2 days old young"), country, date. No onset/offset | WAV served; ~48 kHz mono estimated from file size (unverified) | 3/3/3/4/2 (NC-ND must not be used for derivatives) | https://xeno-canto.org/species/Capreolus-capreolus |
| Tierstimmenarchiv (MfN Berlin) | 🟢 items viewable via DDB; audio via archive web interface | unknown (a few items) | CC BY-NC-SA 4.0 | Call type ("Bellen"), age "ausgewachsen"; no sex | unknown | 2/1/4/2/3 | https://www.deutsche-digitale-bibliothek.de/item/QKJZL6JN5JSYVJIZKNMYQCTMRPIYWVB4 |
| Naturblick (MfN) roe deer "Schrecken" clip | ⚪ one clip, CC BY-SA 3.0 per page | 1 clip | CC BY-SA 3.0 (as stated by search snippet) | Alarm bark | unknown | 1/1/4/5/4 | https://naturblick.museumfuernaturkunde.berlin/species/portrait/675?lang=en |
| Reby et al. "Contexts and possible functions of barking in roe deer" | ⚪ paper only; Sussex repository says files not publicly available; figshare record 23326844 has 0 files | n/a | n/a | Contexts, sex, individual (paper-level) | n/a | n/a | https://sussex.figshare.com/articles/journal_contribution/Contexts_and_possible_functions_of_barking_in_roe_deer/23326844 |
| Freesound roe deer sounds | 🟢 pages exist (login or API key needed to download) | a handful (Philip_Goddard rut challenges, klankbeeld bark soundscape) | Attribution CC per uploader, others unverified | Free-text tags | unknown | 2/1/3/2/3 | https://freesound.org/people/Philip_Goddard/sounds/706657 |
| Macaulay Library | 🟢 e.g. asset 36230 "barking during courtship encounter" (NL), 36188; site blocked bots, so counts unverified | unknown | Typically restrictive, unverified | Behaviour notes | unknown | 3/1/3/1/1 | https://macaulaylibrary.org/asset/36230 |

## 3. Per-dataset notes

**xeno-canto** (primary; counts scraped from the species pages 1–8, 209 rows = the 209 foreground recordings).
- Call-type field by recording count and minutes:

| Type tag | Recs | Minutes |
|---|---|---|
| call | 88 | ~120 |
| alarm call | 68 | ~79 |
| (blank) | 20 | ~24 |
| mating call | 7 | ~9 |
| alarm call + call | 6 | ~2 |
| uncertain | 5 | ~7 |
| song | 3 | ~8 |
| begging call | 2 | ~2 |
| agonistic call | 2 | ~1 |
| alarm + call + defensive | 2 | ~1 |
| begging + call | 1 | ~2 |
| call + defensive | 1 | <1 |
| call + social | 1 | <1 |
| duet | 1 | <1 |
| call + "aboiements" | 1 | ~1 |
| social call "Buck following goat" | 1 | <1 |

- Countries: France 75, UK 29, Germany 19, **Sweden 17** (11 call, 3 alarm, 2 blank, 1 social), Spain 16, Italy 11, Poland 8, Netherlands 6.
- Many recordings are long ambient takes (dawn chorus, owls) with roe deer barks sparsely in them. Expect to cut clips by hand or with a detector. Clean bark minutes will be far below 4 h.
- No xeno-canto tag for sex, "fiep", "Sprengfiep" or "Angstgeschrei". Check the remarks of each recording for "female", "buck", "fawn" (example: XC784586 labelled "Female Roe Deer", ID by Frank Holzapfel; XC413415 "with male roe-deer bark").
- API v2 is dead and v3 needs a key (`Missing or invalid 'key'`). Direct `/download` links worked without a key.
- Licenses are overwhelmingly NC-SA/NC-ND. Fine for a hackathon prototype with attribution. Do not redistribute NC-ND derived audio.

**Tierstimmenarchiv**: DDB item shows call type Bellen, adult, Frommolt, rights held by MfN, CC BY-NC-SA 4.0. No direct audio URL on the DDB page. The partner record is `tierstimmenarchiv.de/webinterface/contents/showdetails.php?...unique_id=TSA:Capreolus_capreolus_DIG_80_4_1`. A 1966 copy also exists per search results. Further DDB items (Ruf, Bellen) not individually verified.

**Reby et al. data**: Search results indicate barks allow sex classification from a small frequency band (93.5%) and identity (70%). Rossi et al. 2002 (Hystrix) worked from 96 barks. Neither has public audio that I found.

**Zenodo, Hugging Face, GitHub**: nothing on roe deer audio (see rejected).

**Prior art, generative**: nothing found for deer or ungulates. Closest are bird diffusion work (arXiv 2509.00318 "Towards high-fidelity and controllable bioacoustic generation via enhanced diffusion learning"), ORCA-WHISPER (killer whale sound types) and a 2026 arXiv paper 2610.16382 "Behavior-Conditioned Animal Vocalization Generation" (abstract not read; relevant to our idea, worth a look). Detection (not generation) work exists for red deer roars (Remote Sensing 14, 2464) and milu deer (https://github.com/Imageomics/milu-deer-bioacoustics).

**Flox and deterrents** (for context):
- Flox plays species-specific sounds triggered by a camera and varies them to avoid habituation. Trials with Alstom on Swedish rail included roe deer (https://www.railway-technology.com/news/alstom-flox-ai-wildlife-detection-sweden/). No published roe deer playback efficacy data from Flox found.
- Independent: Slovenian highway acoustic deterrents reduced roe deer roadkill early, effect faded (Wildlife Biology, bioone 10.2981/wlb.2004.011 is a Danish acoustic road marking study that found no long-term effect, habituation). White-tailed deer whistles gave no behaviour change (J. Wildl. Manage. 2009). Red deer ultrasound unsuitable (2024, Bioacoustics).
- No "Wildwarner" audio files found published.

## 4. Label vocabulary (usable control tags)
- **From xeno-canto**: `alarm call` (bark), `call`, `mating call`, `begging call` (fawn), `agonistic call`, `defensive call`, `social call`, `song` (suspect label).
- **From Tierstimmenarchiv**: `Bellen` (bark), `Ruf` (call); age adult.
- **From recordist remarks (manual)**: sex (buck/doe), age (fawn), rut vs territorial season (use date: bark rate peaks in the territorial period, Rossi 2002; rut is mid-Jul to Aug), country, recorder.
- **Not available as labels anywhere found**: Fiep vs Sprengfiep vs Angstgeschrei. These would need manual relabelling from fawn or rut clips.
- Suggested derived tags: `[species=roe_deer][call=bark|contact|rut|fawn][context=alarm|territorial|rut][sex=buck|doe|unk][season=month]`.

## 5. Gaps and risks
- Labels are weak, subjective and inconsistent: "call" covers barks and fiep alike. Needs listening or an audio classifier to split.
- No distress scream, Sprengfiep or buck panting labels. Expect to build them by hand.
- License: mostly NC-SA and NC-ND, attribution required. Fine for a non-commercial prototype, so keep `metadata.csv`.
- Bandwidth: roe deer barks are mostly below 10 kHz (not verified here), so a 24 kHz codec should be OK, but verify.
- Noise: field recordings with birds, wind, dogs; background-only recordings (124) are not usable as targets.
- Access: Macaulay and xeno-canto web fetch is bot-blocked from some clients, and the xeno-canto API needs a key.
- I could not verify per-file sample rate or the Tierstimmenarchiv item count.

## 6. Searched but rejected
- Zenodo `roe deer`, `Capreolus capreolus`, `deer vocalization`, `ungulate vocalization`: only genetics, habitat, ecology; "Vocalizations in the plains zebra" (zenodo 12200413, 185 MB, CC0) is zebra, not roe.
- Hugging Face `deer`: no audio datasets.
- GitHub `roe deer audio`: nothing. `deer bioacoustic`: only milu deer pipeline (not roe deer).
- AWS Open Data registry search: page returned, no deer audio found (not exhaustively checked).
- Rossi et al. 2002 barking (96 barks): paper only, no audio.
- BBC Sound Effects, British Library, Naturhistoriska riksmuseet, SLU, hunting associations: not checked in this pass (time), status unknown.
- iNaturalist API: total sound observations 899 (all grades) for the taxon. Team is analysing separately.
