#!/usr/bin/env bash
# Launch TangoFlux fine-tuning on the VM from the released checkpoint.
#   bash Code/gen/run_finetune.sh Code/gen/finetune.yaml          # full run
#   bash Code/gen/run_finetune.sh Code/gen/finetune_smoke.yaml    # 2-epoch smoke test on 32 clips
# Run from ~/work/Fixathon (inside tmux for the full run).
set -euo pipefail
W="$HOME/work"
# shellcheck disable=SC1091
source "$W/venv/bin/activate"
cd "$W/Fixathon"
export TF_VAE="$W/ckpt/tangoflux_base/vae.safetensors" WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - "$1" <<'EOF'
import json, os, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))["model"]
base = json.load(open(os.path.expanduser("~/work/ckpt/tangoflux_base/config.json")))
arch = ("num_layers", "num_single_layers", "in_channels", "attention_head_dim", "joint_attention_dim",
        "num_attention_heads", "audio_seq_len", "text_encoder_name")
bad = {k: (cfg.get(k), base.get(k)) for k in arch if k in base and cfg.get(k) != base.get(k)}
print("base config.json:", base)
assert not bad, f"model config differs from released checkpoint: {bad}"
EOF
accelerate launch --config_file Code/gen/accelerate_1gpu.yaml "$W/TangoFlux/tangoflux/train.py" \
  --config "$1" --checkpointing_steps best --save_every 10 --seed 0 \
  --load_from_checkpoint "$W/ckpt/tangoflux_base/tangoflux.safetensors" "${@:2}"
