#!/usr/bin/env python3
"""Fetch per-species animal sound recordings from the public iNaturalist API.

Avoids downloading the 81 GB iNatSounds tarball when we only need a few species.
Writes audio + metadata.csv (license, attribution, location, observer notes) to
Dataset/raw/inat_api/<taxon_slug>/.

Respects iNat API guidance: ~1 request/second, generic User-Agent, and media limits
(stay well under 5 GB/hour). Only openly licensed sounds are kept by default.

Examples
--------
  python3 Code/data/inat_fetch.py "Vulpes vulpes" --max 200
  python3 Code/data/inat_fetch.py "Capreolus capreolus" --max 300 --to-wav 22050
  python3 Code/data/inat_fetch.py "Vulpes vulpes" --count          # just report how many exist
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API_ROOT = "https://api.inaturalist.org/v1"
API = API_ROOT + "/observations"
UA = {"User-Agent": "fixathon-bioacoustics-prototype/0.1 (research, non-commercial)"}
OPEN_LICENSES = {"cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa", "cc-by-nd", "cc-by-nc-nd"}


def get_json(params: dict, endpoint: str = API) -> dict:
    url = endpoint + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            wait = 2 ** attempt
            print(f"  api error ({e}); retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise SystemExit("iNat API unreachable")


def resolve_taxon(name: str) -> dict:
    """Exact scientific-name match → taxon record (observations then include subspecies)."""
    res = get_json({"q": name, "per_page": 30}, API_ROOT + "/taxa").get("results", [])
    for t in res:
        if t.get("name", "").lower() == name.lower():
            return t
    raise SystemExit(f"no exact taxon match for {name!r}; candidates: {[t.get('name') for t in res[:8]]}")


def controlled_terms() -> tuple[dict, dict]:
    """iNat annotation ids → labels (e.g. 1 → 'Life Stage', 2 → 'Adult')."""
    attrs, vals = {}, {}
    try:
        for t in get_json({}, API_ROOT + "/controlled_terms").get("results", []):
            attrs[t["id"]] = t.get("label", "")
            for v in t.get("values", []):
                vals[v["id"]] = v.get("label", "")
    except SystemExit:
        pass
    return attrs, vals


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as fh:
        shutil.copyfileobj(r, fh)


def to_wav(src: Path, sr: int) -> Path | None:
    dst = src.with_suffix(".wav")
    if dst.exists():
        return dst
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), str(dst)]
    elif shutil.which("afconvert"):  # macOS built-in
        cmd = ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sr}", "-c", "1", str(src), str(dst)]
    else:
        print("  no ffmpeg/afconvert; skipping wav conversion", file=sys.stderr)
        return None
    res = subprocess.run(cmd, capture_output=True)
    return dst if res.returncode == 0 and dst.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("taxon", help='scientific name, e.g. "Vulpes vulpes"')
    ap.add_argument("--max", type=int, default=100, help="max sound files to download")
    ap.add_argument("--quality", default="research", help="research | needs_id | any")
    ap.add_argument("--licenses", default=",".join(sorted(OPEN_LICENSES)),
                    help="comma-separated sound licenses to keep (default: all CC/CC0)")
    ap.add_argument("--place-id", type=int, default=None, help="iNat place_id filter (e.g. 7599 = Sweden)")
    ap.add_argument("--to-wav", type=int, default=None, metavar="SR", help="also convert to mono WAV at SR Hz")
    ap.add_argument("--count", action="store_true", help="only print how many observations exist")
    ap.add_argument("--out", default=None, help="output dir (default Dataset/raw/inat_api/<slug>)")
    a = ap.parse_args()

    taxon_rec = resolve_taxon(a.taxon)
    print(f"taxon: {taxon_rec['name']} ({taxon_rec.get('preferred_common_name', '')}), id {taxon_rec['id']}, rank {taxon_rec.get('rank')}")
    base = {"taxon_id": taxon_rec["id"], "sounds": "true", "per_page": 200, "order_by": "id", "order": "asc"}
    if a.quality != "any":
        base["quality_grade"] = a.quality
    if a.place_id:
        base["place_id"] = a.place_id

    first = get_json({**base, "per_page": 0})
    total = first.get("total_results", 0)
    print(f"{a.taxon}: {total} observations with sounds (quality={a.quality})")
    if a.count:
        return

    attr_lbl, val_lbl = controlled_terms()
    keep = {s.strip().lower() for s in a.licenses.split(",") if s.strip()}
    slug = re.sub(r"[^a-z0-9]+", "_", a.taxon.lower()).strip("_")
    out = Path(a.out) if a.out else ROOT / "Dataset" / "raw" / "inat_api" / slug
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "metadata.csv"
    have = set()
    if meta_path.exists():
        with meta_path.open() as fh:
            have = {row["sound_id"] for row in csv.DictReader(fh)}

    fields = ["sound_id", "obs_id", "file", "wav", "license", "attribution", "taxon", "common_name",
              "observed_on", "lat", "lon", "place_guess", "description", "annotations", "obs_url", "sound_url"]
    new_file = not meta_path.exists()
    fh = meta_path.open("a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new_file:
        w.writeheader()

    got, skipped_lic, id_above = 0, 0, 0
    while got < a.max:
        page = get_json({**base, "id_above": id_above})
        results = page.get("results", [])
        if not results:
            break
        for o in results:
            id_above = max(id_above, o["id"])
            for s in o.get("sounds") or []:
                if got >= a.max:
                    break
                sid = str(s.get("id"))
                lic = (s.get("license_code") or "").lower()
                url = s.get("file_url")
                if not url or sid in have:
                    continue
                if lic not in keep:
                    skipped_lic += 1
                    continue
                ext = Path(urllib.parse.urlparse(url).path).suffix or ".audio"
                dest = out / f"{o['id']}_{sid}{ext}"
                try:
                    download(url, dest)
                except Exception as e:  # noqa: BLE001
                    print(f"  download failed {url}: {e}", file=sys.stderr)
                    continue
                wav = to_wav(dest, a.to_wav) if a.to_wav else None
                loc = (o.get("location") or ",").split(",")
                taxon = o.get("taxon") or {}
                ann = [f"{attr_lbl.get(x.get('controlled_attribute_id'), x.get('controlled_attribute_id'))}="
                       f"{val_lbl.get(x.get('controlled_value_id'), x.get('controlled_value_id'))}"
                       for x in o.get("annotations") or []]
                w.writerow({
                    "sound_id": sid, "obs_id": o["id"], "file": dest.name, "wav": wav.name if wav else "",
                    "license": lic, "attribution": s.get("attribution", ""),
                    "taxon": taxon.get("name", ""), "common_name": taxon.get("preferred_common_name", ""),
                    "observed_on": o.get("observed_on", ""), "lat": loc[0], "lon": loc[1] if len(loc) > 1 else "",
                    "place_guess": o.get("place_guess", ""),
                    "description": (o.get("description") or "").replace("\n", " ")[:500],
                    "annotations": ";".join(ann), "obs_url": o.get("uri", ""), "sound_url": url,
                })
                fh.flush()
                got += 1
                have.add(sid)
                if got % 25 == 0:
                    print(f"  {got}/{a.max} downloaded")
        time.sleep(1.0)  # API rate limit
    fh.close()
    print(f"done: {got} new files in {out} (skipped {skipped_lic} with non-open licenses)")


if __name__ == "__main__":
    main()
