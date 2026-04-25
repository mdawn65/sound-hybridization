"""
Download bird audio from ESC-50 (karolpiczak/ESC-50, GitHub).
ESC-50 is a CC-licensed environmental sound dataset; bird files are WAV,
served directly from raw.githubusercontent.com.

Only downloads four bird/avian classes: chirping_birds, crow, hen, rooster.
Everything else in ESC-50 is ignored.

Usage:
    python scripts/download_birds.py
"""

import csv
import io
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"
META_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
BIRD_CLASSES = {"chirping_birds", "crow", "hen", "rooster"}
OUT_DIR = Path(__file__).parent.parent / "data" / "raw"


def fetch_metadata() -> list[dict]:
    req = urllib.request.Request(META_URL, headers={"User-Agent": "research/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        text = resp.read().decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    return [row for row in reader if row["category"] in BIRD_CLASSES]


def download_file(filename: str, out_path: Path) -> bool:
    if out_path.exists():
        print(f"  skip (exists): {filename}")
        return True
    url = BASE_URL + filename
    req = urllib.request.Request(url, headers={"User-Agent": "research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        out_path.write_bytes(data)
        return True
    except Exception as e:
        print(f"  ERROR {filename}: {e}")
        return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Fetching ESC-50 metadata...")
    records = fetch_metadata()

    by_class: dict[str, list] = {}
    for row in records:
        by_class.setdefault(row["category"], []).append(row["filename"])

    print(f"Found {len(records)} bird recordings across {len(by_class)} classes:\n")
    for cls, files in sorted(by_class.items()):
        print(f"  {cls}: {len(files)} files")

    print(f"\nDownloading to {OUT_DIR} ...\n")
    total_ok = 0
    for cls in sorted(by_class):
        print(f"[{cls}]")
        for i, filename in enumerate(by_class[cls], 1):
            out_path = OUT_DIR / filename
            ok = download_file(filename, out_path)
            if ok:
                total_ok += 1
            print(f"  {i:2d}/{len(by_class[cls])}  {filename}  {'OK' if ok else 'FAILED'}")
            time.sleep(0.1)

    print(f"\nDone. {total_ok}/{len(records)} files saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
