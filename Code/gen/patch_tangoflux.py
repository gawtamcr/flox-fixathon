#!/usr/bin/env python3
"""Patch a TangoFlux checkout for single-GPU fine-tuning from the released checkpoint (idempotent).

  python Code/gen/patch_tangoflux.py ~/work/TangoFlux

1. VAE: upstream loads `stabilityai/stable-audio-open-1.0` (a GATED repo: we don't accept
   terms on the team's behalf). Load the identical VAE shipped in the TangoFlux snapshot
   instead (path from env TF_VAE), exactly like upstream inference does.
2. Fix the VAE freeze loop (sets module attr instead of param.requires_grad).
3. `model.device` doesn't exist on a plain nn.Module (single GPU, no DDP wrapper):
   use `accelerator.device`.
Other fixes are runtime flags: WANDB_MODE=disabled, our accelerate config, and
--load_from_checkpoint <snapshot>/tangoflux.safetensors.
"""
import sys
from pathlib import Path

REPL = [
    ('    vae = AutoencoderOobleck.from_pretrained(\n        "stabilityai/stable-audio-open-1.0", subfolder="vae"\n    )\n',
     '    vae = AutoencoderOobleck()\n'
     '    from safetensors.torch import load_file as _load_vae\n'
     '    vae.load_state_dict(_load_vae(os.environ["TF_VAE"]))  # patched: VAE from TangoFlux snapshot\n'),
    ("    for param in vae.parameters():\n        vae.requires_grad = False\n        vae.eval()\n",
     "    for param in vae.parameters():\n        param.requires_grad = False  # patched\n    vae.eval()\n"),
    ("device = model.device\n", "device = accelerator.device  # patched\n"),
    # upstream breaks out after the last epoch's training steps, BEFORE eval/save, so the final weights are lost
    ("        if completed_steps >= args.max_train_steps:\n            break\n",
     "        # patched: no early break, so the last epoch is also evaluated and saved\n"),
]


# 4. Optional masked loss (env TF_MASKED_LOSS=1, BeVo-style "event-aware"): our 3-10 s clips are zero-padded to
#    30 s, so ~80% of the default loss is padding. With the flag, the SFT loss only covers frames with real
#    audio (+10 frames ~0.5 s so the model still learns how a sound ends). Default behaviour is unchanged.
REPL_MODEL = [
    ("""            target = noise - latents
            loss = torch.mean(
                ((model_pred.float() - target.float()) ** 2).reshape(
                    target.shape[0], -1
                ),
                1,
            )
            loss = loss.mean()
""",
     """            target = noise - latents
            import os as _os  # patched: optional masked loss
            _err = (model_pred.float() - target.float()) ** 2
            if _os.environ.get("TF_MASKED_LOSS") == "1":
                _fr = torch.arange(_err.shape[1], device=_err.device)[None, :]
                _lim = torch.ceil(duration.to(_err.device).float() * _err.shape[1] / self.max_duration) + 10
                _valid = (_fr < _lim[:, None]).float()
                loss = ((_err.mean(-1) * _valid).sum(1) / _valid.sum(1)).mean()
            else:
                loss = torch.mean(_err.reshape(target.shape[0], -1), 1)
                loss = loss.mean()
"""),
]


def apply(f: Path, repl) -> None:
    src = f.read_text()
    orig = f.with_suffix(".py.orig")
    if not orig.exists():
        orig.write_text(src)
    changed = 0
    for old, new in repl:
        if new in src and old not in src:
            continue
        n = src.count(old)
        assert n >= 1, f"pattern not found in {f}:\n{old}"
        src = src.replace(old, new)
        changed += n
    f.write_text(src)
    print(f"patched {f} ({changed} replacements)")


# train_dpo.py has the same gated-VAE / freeze / model.device issues (its early break is inside the step loop: fine)
REPL_DPO = REPL[:3]


def main() -> None:
    root = Path(sys.argv[1]).expanduser() / "tangoflux"
    apply(root / "train.py", REPL)
    apply(root / "model.py", REPL_MODEL)
    apply(root / "train_dpo.py", REPL_DPO)


if __name__ == "__main__":
    main()
