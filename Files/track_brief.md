# Our track: Physical AI → Track 1 (Flox) → Alternative C

> **What Did the Fox 🦊 Say? Generate Animal Sounds**
>
> Text-to-speech models can synthesize human voices and language. But what if we could teach them to bark, howl, grunt or screech? Your challenge is to **fine-tune a text-to-speech model to generate controllable animal sounds**, exploring the foundations of a **Text-to-Animal-Communication** model. **Be mindful of anthropocentric biases.** Words and syllables may not be the best fit. **Experiment with tags, musical notes or other ways of representing animal vocalisations.**
>
> Controllable animal audio could support smarter wildlife interactions and help fill gaps in bioacoustic datasets where real recordings are rare.

**Output:** a working prototype or proof of concept, plus a short video for the jury (see [event_info.md](event_info.md)).

**Official tip for this alternative:** *"For animal sound generation, compare the acoustic characteristics of generated sounds with real recordings."*

**Starter-prompt guidance (from the brief):** prioritise a small, working, credible solution over an ambitious, incomplete one. Do not invent missing data or present synthetic data as real observations. Be transparent about assumptions and limitations. Compare against real-world examples or a simple baseline where possible.

## About Flox (context for framing)
> *Flox Intelligence combines AI, bioacoustics, and behavioral science to decode how wildlife communicates — and uses animals' own language to tell them to stay away. We learn from every encounter, continuously refining our technology in collaboration with leading wildlife scientists.*

Track 1 framing: animals crossing roads and railways and entering airports and farmland. Fences and deterrents are expensive, ineffective or harmful. Flox detects wildlife, understands its behaviour and **guides animals away from danger without harming them**.

## Key phrases from the brief to hit explicitly (likely jury lens)
- **"fine-tune a text-to-speech model"**: the core technical ask.
- **"controllable"**: show that changing the control input changes the output in a predictable, measurable way.
- **"anthropocentric biases" / "tags, musical notes or other representations"**: the representation of the control signal is itself part of the challenge.
- **"fill gaps in bioacoustic datasets where real recordings are rare"**: a data-augmentation angle that can be measured with a downstream classifier or detector.
- **"smarter wildlife interactions"**: Flox's deterrence use case.

## Other alternatives in the same track (for reference only)
- **A. Where Exactly Is That Moose?** Ground cameras meet satellite view. Localise a detected animal on a map.
- **B. Floxland.** Synthetic wildlife camera footage. Does a detector trained on it do better on real data?

Full verbatim page, including the other two Physical AI tracks: [challenge_physical_ai_full.md](challenge_physical_ai_full.md)
