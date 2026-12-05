# Candidate models & tools (availability checked on Hugging Face 2026-12-04)

These are inputs for the brainstorm, not decisions. "gated=auto" means you click "accept" on HF (instant) and need an HF token.

## 1. TTS models we could fine-tune (literal fit to "fine-tune a TTS model")
| Model | License | Size / codec | Why it's interesting for animal sounds |
|---|---|---|---|
| `canopylabs/orpheus-3b-0.1-ft` (gated=auto) | Apache-2.0 | Llama-3.2-3B LM over **SNAC 24 kHz** tokens | The "TTS = LLM over audio tokens" recipe. New tag tokens (e.g. `<fox><bark><x3>`) are just text, and LoRA fine-tuning recipes exist (e.g. Unsloth). Fits on one H100. |
| `parler-tts/parler-tts-mini-v1` | Apache-2.0 | ~880M, DAC codec | **Two inputs**: a "transcript" plus a **natural-language description**. Maps naturally to *description = species/context, transcript = call-unit/note sequence*. Official training scripts available. |
| `sesame/csm-1b` (gated=auto) | Apache-2.0 | 1B, Mimi codec | Conversational TTS. Context-conditioned. |
| `nari-labs/Dia-1.6B` | Apache-2.0 | 1.6B, DAC | Already supports non-verbal tags like `(laughs)`, so it's a precedent for tag control. |
| `SWivid/F5-TTS` | CC-BY-NC (weights) | flow matching on mel | Strong fine-tuning tooling. Character/phoneme-oriented. |
| `suno/bark` | MIT | GPT-style, EnCodec | Already does non-speech sounds zero-shot (a quick baseline). Fine-tuning is awkward. |

## 2. Text-to-audio (general sound) models: natural for non-speech, less literally "TTS"
| Model | License | Notes |
|---|---|---|
| `stabilityai/stable-audio-open-1.0` / `-small` (gated=auto) | Stability community license | 44.1 kHz. `stable-audio-tools` supports fine-tuning. Small (~341M) runs on a laptop. |
| `facebook/audiogen-medium` | CC-BY-NC | 1.5B, audiocraft training code |
| `cvssp/audioldm2`, `declare-lab/tango2` | CC-BY-NC-SA | Latent diffusion, diffusers support |

**Zero-shot baseline idea:** prompt these as-is with "a red fox barking at night" and compare against our fine-tuned model.

## 3. Audio codecs / tokenizers (check reconstruction on animal audio FIRST)
`hubertsiuzdak/snac_24khz` (MIT), `kyutai/mimi` (CC-BY-4.0), `descript/dac_44khz`, `facebook/encodec_24khz`. All are speech/music-trained. **Test encode→decode on fox/bird/hyena clips before building on any of them.** If the codec can't reproduce a sound, the TTS can't generate it either. 24 kHz codecs drop content above 12 kHz.

## 4. Evaluation: "compare generated sounds with real recordings"
| Tool | License | Use |
|---|---|---|
| `davidrrobinson/BioLingual` | (HF, CLAP) | Animal-sound **CLAP**: text↔audio similarity and zero-shot species classification of generated clips |
| `EarthSpeciesProject/NatureLM-audio` | CC-BY-NC-SA | Bioacoustic audio-LLM ("what species/call is this?"). Acts as an independent judge. |
| BirdNET (`pip install birdnetlib`) / Google Perch (Kaggle/TF-Hub) | various | Bird species classifiers. Check whether the classifier recognises the generated species. |
| `laion/clap-htsat-unfused` | Apache-2.0 | General CLAP score |
| FAD (Fréchet Audio Distance) | – | Distribution distance real vs. generated (on CLAP/BEATs/PANNs embeddings) |
| librosa features | – | F0 contour, duration, bandwidth, spectral centroid, syllable rate: shows that **controls** actually change the right acoustics |

## 5. Prior art to cite or position against (from memory, verify before putting in the deck)
- Google **DolphinGemma** (2025): LLM over dolphin-sound tokens.
- Project CETI **WhAM** (2025): generative sperm-whale coda model.
- Earth Species Project **NatureLM-audio** / **BioLingual**: bioacoustic foundation models (understanding, not generation).

## 6. Compute
- **Local:** MacBook M3, 16 GB, torch MPS works (`.venv`). Good for data prep, inference of small models and codec tests. Not for 1B+ fine-tunes.
- **Nebius AI Cloud: $100/team.** An H100 at roughly $2–3/h on-demand (spot is cheaper; the price wasn't filled in on the Notion page, so confirm in the console) gives about 30–45 GPU-hours. **Stop the VM when idle.**
- Nebius Token Factory ($100) and Claude API ($50/person) for LLM-based captioning or labelling of clips, and for agents.
- Organiser tools not needed for this alternative: Isaac Sim / Omniverse (RTX PRO 6000, simulation), Atech, Qualia.
