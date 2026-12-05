#!/usr/bin/env python3
"""Create/update the listening-test Space and its private responses dataset.

  python -I Code/study/push_space.py            # pushes Dataset/processed/space (built by make_study.py)
Token: HF_TOKEN from .env (never printed). Space secret HF_TOKEN + variable RESULTS_REPO are set so the
app can append answers to the PRIVATE dataset.
"""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
SPACE = "Gawtam/what-did-the-fox-say"
RESULTS = "Gawtam/fixathon-responses"


def token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                tok = line.split("=", 1)[1].strip().strip("'\"")
    assert tok, "HF_TOKEN missing"
    return tok


def main() -> None:
    tok = token()
    api = HfApi(token=tok)
    api.create_repo(RESULTS, repo_type="dataset", private=True, exist_ok=True)
    assert api.repo_info(RESULTS, repo_type="dataset").private, "responses dataset must be private"
    api.create_repo(SPACE, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)
    api.add_space_secret(SPACE, "HF_TOKEN", tok)
    api.add_space_variable(SPACE, "RESULTS_REPO", RESULTS)
    folder = ROOT / "Dataset" / "processed" / "space"
    api.upload_folder(repo_id=SPACE, repo_type="space", folder_path=str(folder), ignore_patterns=["responses/*"],
                      delete_patterns=["stimuli/**", "gallery/**"], commit_message="Update listening test")
    print(f"Space → https://huggingface.co/spaces/{SPACE}")
    print(f"responses (private) → https://huggingface.co/datasets/{RESULTS}")


if __name__ == "__main__":
    main()
