"""Zip the code + data for upload as a Kaggle Dataset: kaggle/ueft_ids_code.zip (top folder AOC-IDS/).

  python scripts/make_kaggle_bundle.py

Takes the files git tracks plus new, not-ignored files (so uncommitted work is included), and leaves out results
JSONs, checkpoints, caches and earlier bundles. Upload the zip on kaggle.com → Datasets → New Dataset, then add that
dataset as input to the notebook (kaggle/UEFT-IDS_kaggle.ipynb). Kaggle unpacks it.
"""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "ueft_ids_code.zip"
SKIP_PREFIX = ("results/local_cpu/", "results/plots/", "kaggle/", "ckpt/", ".claude/", "kaggle_results/", "docs/")


def files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.splitlines()
    keep = []
    for f in out:
        if f.startswith(SKIP_PREFIX) or (f.startswith("results/") and f.endswith(".json")):
            continue
        if (ROOT / f).is_file():
            keep.append(f)
    return keep


def main():
    fs = files()
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in fs:
            z.write(ROOT / f, f"AOC-IDS/{f}")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(fs)} files)")


if __name__ == "__main__":
    main()
