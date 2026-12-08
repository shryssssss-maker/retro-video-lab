"""Zip the benchmark's long videos so they can be downloaded as one file.

CPU session only. Frames and annotations of the frozen development and held-out
videos of manifests/general-vos-v1.json, in the dataset's own folder layout.
"""

import zipfile
from pathlib import Path

DEVELOPMENT = (
    "MKnlVo6x X5U0z8VI KfcCU1ma v3uNUctx kozmQMck 49TNsJzk "
    "ikcMMycg 3nsHQkEK FiRTBMg2 rUaDdVmD 8lxxCA5h 9mBuSvT2"
).split()
HELD_OUT = (
    "dtHbJvYy HNrCxhwd N6CONZUW D4AgqLQL bl6VuRYE NFbsxmYE "
    "VhwRKgVS Gy1gwYZD 8MfWMkrt 7BcOR5aJ gdqCcvs2 nfcT3owb"
).split()


def dataset_root():
    for depth in range(1, 8):
        for found in Path("/kaggle/input").glob("/".join(["*"] * depth)):
            if found.name == "valid" and (found / "JPEGImages").is_dir():
                return found
    raise FileNotFoundError("LVOS is not attached")


root = dataset_root()
for part, videos in (("development", DEVELOPMENT), ("held_out", HELD_OUT)):
    out = Path(f"/kaggle/working/lvos_{part}.zip")
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        for video in videos:
            for kind in ("JPEGImages", "Annotations"):
                for path in sorted((root / kind / video).iterdir()):
                    archive.write(path, f"{kind}/{video}/{path.name}")
                    count += 1
    print(part, count, "files", out.stat().st_size, "bytes")
