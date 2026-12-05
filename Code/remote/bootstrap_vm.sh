#!/usr/bin/env bash
# One-time setup of the Nebius GPU VM (Ubuntu + NVIDIA driver). Run ON the VM:
#   bash ~/work/Fixathon/Code/remote/bootstrap_vm.sh
# Creates ~/work/venv with TangoFlux (pinned deps) + BioLingual deps, downloads the
# TangoFlux checkpoint to ~/work/ckpt/tangoflux_base and caches BioLingual.
set -euo pipefail
W="$HOME/work"
mkdir -p "$W/ckpt" "$W/out"
cd "$W"

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "== apt"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg git tmux python3-venv python3-dev >/dev/null

if [ ! -d "$W/venv" ]; then python3 -m venv "$W/venv"; fi
# shellcheck disable=SC1091
source "$W/venv/bin/activate"
pip install -q --upgrade pip wheel

[ -d "$W/TangoFlux" ] || git clone -q https://github.com/declare-lab/TangoFlux "$W/TangoFlux"
pip install -q -e "$W/TangoFlux"            # pins torch 2.4.0 / diffusers 0.30 / transformers 4.44
pip install -q soundfile librosa pandas matplotlib requests safetensors huggingface_hub scipy

python - <<'EOF'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("declare-lab/TangoFlux", local_dir=os.path.expanduser("~/work/ckpt/tangoflux_base"))
print("TangoFlux ->", p, sorted(os.listdir(p)))
snapshot_download("davidrrobinson/BioLingual")
print("BioLingual cached")
EOF
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo "== done"
