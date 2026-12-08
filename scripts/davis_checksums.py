"""Record size and CRC-32 of every benchmark DAVIS file from the official archive.

Usage: python scripts/davis_checksums.py
Reads only the archive's file listing (a few megabytes), then writes
manifests/davis-crc.json, so a mirrored copy can be checked file by file.
"""

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import remote_zip  # noqa: E402

URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"


def main():
    manifest = json.loads((ROOT / "manifests" / "general-vos-v1.json").read_text())
    videos = {e["video"] for e in manifest["development"]["davis"]}
    files = {}
    with zipfile.ZipFile(remote_zip.HttpRangeFile(URL)) as archive:
        for info in archive.infolist():
            parts = info.filename.split("/")
            if (
                not info.is_dir()
                and len(parts) == 5
                and parts[1] in ("JPEGImages", "Annotations")
                and parts[3] in videos
            ):
                files[f"{parts[1]}/{parts[3]}/{parts[4]}"] = [
                    info.file_size,
                    f"{info.CRC:08x}",
                ]
    out = ROOT / "manifests" / "davis-crc.json"
    out.write_text(json.dumps(files, indent=0, sort_keys=True) + "\n", newline="\n")
    frames = sum(name.startswith("JPEGImages") for name in files)
    print(f"{len(files)} files, {frames} frames")


if __name__ == "__main__":
    main()
