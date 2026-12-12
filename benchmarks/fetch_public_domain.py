"""Fetch 3 public-domain 19th-century oil landscape paintings from Wikimedia Commons.

Preserves each painting's original varied aspect ratio (capped at max edge 1024 px
to match benchmark memory/runtime scale) and writes exact metadata + SHA-256 hashes
to `benchmarks/dataset/public_domain/manifest.json`.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "dataset" / "public_domain"

PAINTINGS = [
    {
        "id": "sierra_nevada",
        "title": "Among the Sierra Nevada, California",
        "artist": "Albert Bierstadt",
        "year": "1868",
        "museum": "Smithsonian American Art Museum",
        "license": "Public Domain (PD-US-expired / PD-Art-100)",
        "commons_file": "Bierstadt - Among the Sierra Nevada Mountains - 1868.jpg",
        "commons_url": "https://commons.wikimedia.org/wiki/File:Bierstadt_-_Among_the_Sierra_Nevada_Mountains_-_1868.jpg",
        "notes": "Wide painterly landscape with foreground deer/trees, sunlit lake cliffs, and misty alpine peaks.",
    },
    {
        "id": "the_oxbow",
        "title": "View from Mount Holyoke, Northampton, Massachusetts, after a Thunderstorm (The Oxbow)",
        "artist": "Thomas Cole",
        "year": "1836",
        "museum": "Metropolitan Museum of Art",
        "license": "Public Domain (CC0 / PD-US-expired / PD-Art-100)",
        "commons_file": "Cole Thomas The Oxbow (The Connecticut River near Northampton 1836).jpg",
        "commons_url": "https://commons.wikimedia.org/wiki/File:Cole_Thomas_The_Oxbow_(The_Connecticut_River_near_Northampton_1836).jpg",
        "notes": "Oil-on-canvas landscape (~1.48:1) with dramatic dark foreground cliff/trees, valley midground, distant hills.",
    },
    {
        "id": "wanderer_fog",
        "title": "Wanderer above the Sea of Fog (Der Wanderer über dem Nebelmeer)",
        "artist": "Caspar David Friedrich",
        "year": "c. 1818",
        "museum": "Hamburger Kunsthalle",
        "license": "Public Domain (PD-US-expired / PD-Art-100)",
        "commons_file": "Caspar David Friedrich - Wanderer above the sea of fog.jpg",
        "commons_url": "https://commons.wikimedia.org/wiki/File:Caspar_David_Friedrich_-_Wanderer_above_the_sea_of_fog.jpg",
        "notes": "Portrait aspect ratio (~0.78:1) oil painting with dark foreground rock/figure, misty crags, distant mountains.",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for p in PAINTINGS:
        # Request 1200px thumbnail via Special:FilePath (fast, polite, preserves exact aspect ratio)
        encoded = urllib.parse.quote(p["commons_file"].replace(" ", "_"))
        url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{encoded}?width=1200"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "concept2mesh-jcgt-benchmark/0.1 (research dataset fetch)"},
        )
        print(f"Downloading {p['id']} from {url} ...")
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw_bytes = resp.read()
            final_url = resp.geturl()

        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        orig_w, orig_h = img.size
        # Cap longest side at 1024 px while preserving exact aspect ratio
        max_side = 1024
        if max(orig_w, orig_h) > max_side:
            scale = max_side / float(max(orig_w, orig_h))
            new_w = max(64, int(round(orig_w * scale)))
            new_h = max(64, int(round(orig_h * scale)))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        out_png = OUT_DIR / f"{p['id']}.png"
        img.save(out_png, format="PNG")
        rec = dict(p)
        rec["path"] = out_png.relative_to(REPO_ROOT).as_posix()
        rec["resolved_download_url"] = final_url
        rec["size"] = [img.width, img.height]
        rec["aspect_ratio"] = round(img.width / float(img.height), 3)
        rec["sha256"] = _sha256_file(out_png)
        records.append(rec)
        print(f"  Saved {out_png.name}: {img.width}x{img.height} (AR={rec['aspect_ratio']}), sha256={rec['sha256'][:12]}...")

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({"paintings": records}, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
