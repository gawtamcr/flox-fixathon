#!/usr/bin/env bash
# Create the project Python env at ./.venv (Python 3.11) and install Code/requirements.txt.
# Usage (from repo root):  bash Code/setup_env.sh      then:  source .venv/bin/activate  (or conda activate ./.venv)
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x .venv/bin/python ]; then
  echo "Using existing .venv ($(.venv/bin/python --version))"
elif command -v conda >/dev/null 2>&1; then
  conda create -y -p ./.venv python=3.11 pip
elif command -v uv >/dev/null 2>&1; then
  uv venv --python 3.11 .venv
else
  python3.11 -m venv .venv || python3 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r Code/requirements.txt
.venv/bin/python -c "import torch, torchaudio, librosa; print('torch', torch.__version__, '| mps', torch.backends.mps.is_available(), '| cuda', torch.cuda.is_available())"

# Audio decoding for iNaturalist .m4a/.mp3: ffmpeg on Linux; macOS falls back to the built-in afconvert.
command -v ffmpeg >/dev/null 2>&1 || echo "NOTE: ffmpeg not found (optional on macOS: brew install ffmpeg)"
