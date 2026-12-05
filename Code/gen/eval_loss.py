#!/usr/bin/env python3
"""Deterministic validation loss for TangoFlux checkpoints: a fair yardstick for hyperparameter tuning.

train.py's val loss re-samples noise and timesteps every epoch (±0.02 jitter) and averages over all
645 latent frames (30 s), although our clips are 3-10 s, so ~80% of the loss is zero-padding.
Here noise/timesteps are fixed by seed (same for every checkpoint) and we report:
  full   = loss over all frames (what train.py logs)
  masked = loss over frames that contain real audio only (what we actually care about)

  python Code/gen/eval_loss.py --ckpts base ../runs/ft1/best ../runs/ft1/epoch_10
A ckpt is `base`, an export dir (tangoflux.safetensors) or an accelerate state dir (model_1.safetensors).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.expanduser("~/work/TangoFlux/tangoflux"))
from diffusers import AutoencoderOobleck  # noqa: E402
from model import TangoFlux  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from utils import read_wav_file  # noqa: E402

SEQ = 645
FPS = SEQ / 30


@torch.no_grad()
def evaluate(model, vae, items, bs, seeds, dev):
    sched = model.noise_scheduler_copy
    full = masked = 0.0
    n = 0
    for seed in seeds:
        for b in range(0, len(items), bs):
            chunk = items[b:b + bs]
            g = torch.Generator().manual_seed(seed * 10007 + b)
            wav = []
            for it in chunk:
                w = read_wav_file(it["location"], 30)
                wav.append(w.repeat(2, 1) if w.shape[0] == 1 else w)
            lat = vae.encode(torch.stack(wav).to(dev)).latent_dist.mean.transpose(1, 2)  # (B, 645, 64)
            B = lat.shape[0]
            dur = torch.tensor([min(30.0, float(it["duration"])) for it in chunk], device=dev)
            enc, emask = model.encode_text([it["captions"] for it in chunk])
            pooled = torch.nanmean(torch.where(emask.unsqueeze(-1).expand_as(enc), enc,
                                               torch.tensor(float("nan"), device=dev)), dim=1)
            pooled = model.fc(pooled)
            enc = torch.cat([enc, model.encode_duration(dur)], dim=1)
            txt_ids = torch.zeros(B, enc.shape[1], 3, device=dev)
            audio_ids = torch.arange(SEQ, device=dev).unsqueeze(0).unsqueeze(-1).repeat(B, 1, 3)
            noise = torch.randn(lat.shape, generator=g).to(dev)
            u = torch.sigmoid(torch.randn(B, generator=g))  # logit-normal(0, 1) timesteps, as in training
            ts = sched.timesteps[(u * sched.config.num_train_timesteps).long()].to(dev)
            sig = model.get_sigmas(ts, n_dim=3, dtype=lat.dtype)
            pred = model.transformer(hidden_states=(1 - sig) * lat + sig * noise, encoder_hidden_states=enc,
                                     pooled_projections=pooled, img_ids=audio_ids, txt_ids=txt_ids, guidance=None,
                                     timestep=ts / 1000, return_dict=False)[0]
            err = ((pred.float() - (noise - lat).float()) ** 2).mean(-1)  # (B, 645)
            valid = torch.arange(SEQ, device=dev)[None, :] < torch.ceil(dur * FPS)[:, None]
            full += err.mean(1).sum().item()
            masked += ((err * valid).sum(1) / valid.sum(1)).sum().item()
            n += B
    return full / n, masked / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--val", default="Dataset/processed/tf_data/val.json")
    ap.add_argument("--base", default=os.path.expanduser("~/work/ckpt/tangoflux_base"))
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default=None, help="append JSON lines here")
    a = ap.parse_args()
    dev = "cuda"
    base = Path(a.base)
    model = TangoFlux(json.load(open(base / "config.json"))).to(dev).eval()
    vae = AutoencoderOobleck()
    vae.load_state_dict(load_file(str(base / "vae.safetensors")))
    vae = vae.to(dev).eval()
    items = json.load(open(a.val))
    for c in a.ckpts:
        p = base / "tangoflux.safetensors" if c == "base" else (
            Path(c) / "tangoflux.safetensors" if (Path(c) / "tangoflux.safetensors").exists() else Path(c) / "model_1.safetensors")
        model.load_state_dict(load_file(str(p)), strict=False)
        full, masked = evaluate(model, vae, items, a.bs, a.seeds, dev)
        row = {"ckpt": c, "val_full": round(full, 4), "val_masked": round(masked, 4), "n": len(items), "seeds": a.seeds}
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
