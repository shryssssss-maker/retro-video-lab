"""Fetch what a local GPU run needs into data/local/ (ignored by Git).

Usage: python scripts/fetch_local.py
Weights and source archives from their official hosts, and the DAVIS archive.
A file already there is kept. Prints the size, time and SHA-256 of each.
"""

import hashlib
import json
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "local"
WEIGHTS = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
CODE = "https://github.com/{}/archive/{}.tar.gz"
FILES = {
    "sam2.1_hiera_base_plus.pt": WEIGHTS + "sam2.1_hiera_base_plus.pt",
    "sam2.1_hiera_large.pt": WEIGHTS + "sam2.1_hiera_large.pt",
    "davis.zip": (
        "https://data.vision.ee.ethz.ch/csergi/share/davis/"
        "DAVIS-2017-trainval-480p.zip"
    ),
}
REPOS = {
    "sam2": ("facebookresearch/sam2", "2b90b9f5ceec907a1c18123530e92e794ad901a4"),
    "samurai": ("yangchris11/samurai", "76ba195984892b0d1e3db5d9c9f90bb62175680a"),
    "sam2long": ("Mark12Ding/SAM2Long", "d70b50a7936fec55af201244ecde3d4433aff943"),
    "dam4sam": ("jovanavidenovic/DAM4SAM", "aad389b85c224bd408da8923e8fcb96410cf7e30"),
}


def download(url, path):
    if path.exists():
        return None
    started = time.time()
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as response:
        with open(partial, "wb") as file:
            while block := response.read(1 << 20):
                file.write(block)
    partial.replace(path)
    return round(time.time() - started, 1)


def describe(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    record = {}
    for name, (repo, commit) in REPOS.items():
        archive = OUT / f"{name}.tar.gz"
        seconds = download(CODE.format(repo, commit), archive)
        if not (OUT / "repos" / name).exists():
            with tarfile.open(archive) as source:
                source.extractall(OUT / "repos" / name, filter="data")
        record[name] = {"seconds": seconds, **describe(archive)}
        print(name, record[name], flush=True)
    for name, url in FILES.items():
        seconds = download(url, OUT / name)
        record[name] = {"seconds": seconds, **describe(OUT / name)}
        print(name, record[name], flush=True)
    if not (OUT / "DAVIS").exists():
        with zipfile.ZipFile(OUT / "davis.zip") as archive:
            archive.extractall(OUT)
    (OUT / "fetched.json").write_text(json.dumps(record, indent=1))
    print("done")


if __name__ == "__main__":
    sys.exit(main())
