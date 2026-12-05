#!/usr/bin/env python3
"""Download Fixathon bioacoustic datasets (selectively) into ../../Dataset/raw/<name>/.

Zenodo files are verified against the md5 the Zenodo API publishes. Downloads resume
(curl -C -), so re-running the same command is safe.

Examples
--------
  python3 Code/data/download.py --list                      # show all datasets + files + sizes
  python3 Code/data/download.py dcase2021 --files Development_Set.zip
  python3 Code/data/download.py fasd13 --files JS.zip RS.zip HW.zip
  python3 Code/data/download.py wabad --files "Pooled annotations.csv" Metadata.csv
  python3 Code/data/download.py inat_sounds --files train.json.tar.gz
  python3 Code/data/download.py fasd13 --all --max-gb 5      # everything <= 5 GB per file
  python3 Code/data/download.py dcase2021 --files Development_Set.zip --extract
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "Dataset" / "raw"

ZENODO = {
    "dcase2021": "4543504",   # DCASE 2021 Task 5 few-shot bioacoustic dev set (CC-BY-4.0)
    "fasd13": "15843741",     # Fewshot Animal Sound Detection 13 (per-subset licenses)
    "wabad": "17293588",      # World Annotated Bird Acoustic Dataset (CC-BY-NC-4.0 per description)
}

INAT_BASE = "https://ml-inat-competition-datasets.s3.amazonaws.com/sounds/2024/"
INAT_FILES = {  # name: (approx bytes, md5)
    "train.json.tar.gz": (14e6, "d0ae17ef52078194d450a83b5efe68a4"),
    "val.json.tar.gz": (3.7e6, "8e6e4b9628d43e36f1fea4621945403a"),
    "test.json.tar.gz": (4.0e6, "5482f112f05db4ba8576ba425d95d6a7"),
    "train.tar.gz": (81e9, "181c5419220c8a9468a12b8c938469ec"),
    "val.tar.gz": (25e9, "828e4cf96e818228cb3536469cb3fb1c"),
    "test.tar.gz": (27e9, "082a2e96ca34f6c9f61767e33cbf3626"),
}


def zenodo_files(record: str) -> list[dict]:
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as r:
        d = json.load(r)
    out = []
    for f in d["files"]:
        out.append({
            "name": f["key"],
            "size": f["size"],
            "md5": f["checksum"].split(":", 1)[1] if f.get("checksum", "").startswith("md5:") else None,
            "url": f"https://zenodo.org/records/{record}/files/{urllib.parse.quote(f['key'])}?download=1",
        })
    return out


def inat_files() -> list[dict]:
    return [{"name": k, "size": int(v[0]), "md5": v[1], "url": INAT_BASE + k} for k, v in INAT_FILES.items()]


def files_for(ds: str) -> list[dict]:
    return inat_files() if ds == "inat_sounds" else zenodo_files(ZENODO[ds])


def md5sum(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(f: dict, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f["name"]
    if dest.exists() and dest.stat().st_size == f["size"] and f["md5"] and md5sum(dest) == f["md5"]:
        print(f"  ✓ already have {f['name']}")
        return dest
    print(f"  ↓ {f['name']} ({f['size'] / 1e9:.2f} GB)")
    subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-o", str(dest), f["url"]], check=True)
    if f["md5"]:
        got = md5sum(dest)
        if got != f["md5"]:
            sys.exit(f"  ✗ md5 mismatch for {dest}: {got} != {f['md5']} (delete it and retry)")
        print("  ✓ md5 ok")
    return dest


def extract(p: Path) -> None:
    for ext in (".zip", ".tar.gz", ".tgz"):
        if p.name.endswith(ext):
            out = p.parent / p.name[: -len(ext)]
            break
    else:
        return  # not an archive
    if out.exists():
        print(f"  (already extracted → {out})")
        return
    print(f"  ⇲ extracting {p.name} → {out}")
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            z.extractall(out)
    else:
        with tarfile.open(p) as t:
            t.extractall(out, filter="data")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", nargs="?", choices=[*ZENODO, "inat_sounds"])
    ap.add_argument("--list", action="store_true", help="list files and sizes")
    ap.add_argument("--files", nargs="*", default=[], help="file names to download")
    ap.add_argument("--all", action="store_true", help="download all files of the dataset")
    ap.add_argument("--max-gb", type=float, default=None, help="with --all: skip files larger than this")
    ap.add_argument("--extract", action="store_true", help="unzip / untar after download")
    a = ap.parse_args()

    targets = [a.dataset] if a.dataset else [*ZENODO, "inat_sounds"]
    if a.list or not (a.files or a.all):
        for ds in targets:
            fs = files_for(ds)
            print(f"\n{ds}: {len(fs)} files, {sum(f['size'] for f in fs) / 1e9:.2f} GB")
            for f in sorted(fs, key=lambda x: x["size"]):
                print(f"  {f['size'] / 1e9:7.2f} GB  {f['name']}")
        return

    fs = files_for(a.dataset)
    if a.all:
        sel = [f for f in fs if a.max_gb is None or f["size"] <= a.max_gb * 1e9]
    else:
        by = {f["name"]: f for f in fs}
        missing = [n for n in a.files if n not in by]
        if missing:
            sys.exit(f"unknown file(s) {missing}; run with --list")
        sel = [by[n] for n in a.files]
    print(f"{a.dataset}: {len(sel)} file(s), {sum(f['size'] for f in sel) / 1e9:.2f} GB → {RAW / a.dataset}")
    for f in sel:
        p = fetch(f, RAW / a.dataset)
        if a.extract:
            extract(p)


if __name__ == "__main__":
    main()
