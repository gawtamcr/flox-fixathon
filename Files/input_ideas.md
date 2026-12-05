# Beyond text prompts: how should you "ask" for an animal sound?

**For:** the deck (one "vision" slide plus the "Tap to compose" demo) and the voiceover.
**Live demo:** https://gawtam-fox-prototype.static.hf.space/#compose

## The first-principles point
Text describes a *sound*, but in the field nobody wants to describe a sound.
- A Flox operator wants an **effect**: "get that deer off the track".
- The device already knows the **situation**: which animal, how far, how fast, how many nights it has heard us.

So the most natural input isn't words. It's the animal's own structure (rhythm, a real recording), the situation, or the desired outcome.

## Built today: Tap to compose (rhythm in, calls out)
- **How it works:** pick an animal and tap a pattern. Every tap becomes a *different* AI-generated call, exactly on your beat, in real field ambience, near or far. You can download the result as a WAV labelled SYNTHETIC.
- **Why it matters:**
  - Count and spacing are what change an alarm call's meaning, and they're exactly what text failed to control (interval correlation 0.1).
  - A rhythm is a non-verbal, animal-centred "score". That's the brief's "musical notes" idea, made literal.
- **Honest scope:** calls are cut from our model's outputs and placed on the taps. Conditioning the model directly on rhythm is the next step.

## The ladder of inputs (vision slide)
| Input | You give | Status |
|---|---|---|
| **Tags** (today's model) | `roe deer \| alarm bark \| count: 3 \| distance: near` | ✅ built, measured |
| **Rhythm** | taps on a screen = the call pattern | ✅ demo live (Compose tab) |
| **Situation** | Flox sensor state: species, distance, approach speed, nights exposed → rhythm + urgency, fresh variants chosen automatically | next: map sensor → rhythm |
| **Example** | one local recording → endless variants of *that* animal (local dialect, data gaps) | needs audio-to-audio inference |
| **Outcome** | "make it leave the track"; the camera scores whether it worked, and variants that keep working win | the long-term loop: animals' response as the training signal |
| **Animal** | the device hears a call and answers in kind (call and response) | research direction: toward real animal communication |

**One-line slide title:** *From describing sounds to stating intent: the prompt should come from the animal and the situation, not from a keyboard.*

## Voiceover line (optional, ~8 s)
"Text is a clumsy way to describe an animal call. So we let you tap it: every tap becomes a new, AI-generated call, exactly on your beat. Next, Flox's sensors do the tapping."
