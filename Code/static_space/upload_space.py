"""Upload the built static page (Dataset/processed/static_space) to the HF static Space Gawtam/fox-prototype.

  .venv/bin/python -I Code/static_space/upload_space.py      # HF_TOKEN read from .env, never printed
"""
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Dataset" / "processed" / "static_space"
REPO = "Gawtam/fox-prototype"

token = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("HF_TOKEN="))
assert (OUT / "index.html").exists(), "build first: Code/static_space/build_space.py"
HfApi(token=token).upload_folder(repo_id=REPO, repo_type="space", folder_path=str(OUT),
                                 delete_patterns=["audio/*", "img/*", "clips.csv", "test.html", "compose/*", "compose.js", "api/*"],
                                 commit_message="Update prototype page")
print(f"uploaded -> https://huggingface.co/spaces/{REPO}  (page: https://gawtam-fox-prototype.static.hf.space)")
