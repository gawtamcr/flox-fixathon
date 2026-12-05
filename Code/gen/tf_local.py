"""Load TangoFlux from a Hub repo id *or* a local directory.

The upstream `TangoFluxInference` only accepts Hub repo ids (it calls
`snapshot_download(repo_id=name)`). A fine-tuned export lives in a local folder
with the same three files (tangoflux.safetensors, vae.safetensors, config.json),
so we short-circuit snapshot_download when `name` is a directory.
"""
from __future__ import annotations

import os
from unittest import mock


def generate_seeded(tfi, prompt: str, steps: int = 50, duration: float = 10, guidance_scale: float = 4.5, seed: int = 0):
    """Like TangoFluxInference.generate, but actually uses `seed`.

    Upstream `generate()` never passes a seed to `inference_flow`, which calls torch.manual_seed(seed=0)
    itself, so every call returns the SAME audio regardless of any seeding done beforehand.
    """
    import torch

    with torch.no_grad():
        latents = tfi.model.inference_flow(prompt, duration=duration, num_inference_steps=steps,
                                           guidance_scale=guidance_scale, seed=int(seed), disable_progress=True)
        wave = tfi.vae.decode(latents.transpose(2, 1)).sample.cpu()[0]
    return wave[:, : int(duration * tfi.vae.config.sampling_rate)]


def load_tangoflux(name: str = "declare-lab/TangoFlux", device: str | None = None):
    import torch
    import huggingface_hub
    import tangoflux

    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if os.path.isdir(name):
        local = os.path.abspath(name)
        for f in ("tangoflux.safetensors", "vae.safetensors", "config.json"):
            if not os.path.exists(os.path.join(local, f)):
                raise FileNotFoundError(f"{local} is missing {f}")
        fake = lambda *a, **k: local  # noqa: E731
        patches = [mock.patch.object(huggingface_hub, "snapshot_download", fake)]
        if hasattr(tangoflux, "snapshot_download"):
            patches.append(mock.patch.object(tangoflux, "snapshot_download", fake))
        for p in patches:
            p.start()
        try:
            return tangoflux.TangoFluxInference(name=local, device=device)
        finally:
            for p in patches:
                p.stop()
    return tangoflux.TangoFluxInference(name=name, device=device)
