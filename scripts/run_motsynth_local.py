"""Repeat the Phase 3 run on this machine's GPU with another precision.

Usage: GPU_PYTHON scripts/run_motsynth_local.py PRECISION
Same code, prompts and development targets as Phase 3; only the autocast type
and the machine differ. Run with PYTHONPATH holding the pinned SAM 2 and the
extra packages. Output: artifacts/motsynth_PRECISION/ (Phase 3's is untouched).
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "kaggle" / "phase3"), str(ROOT)]

import track  # noqa: E402

from retro import dataset  # noqa: E402

LOCAL = ROOT / "data" / "local"


def main():
    precision = sys.argv[1]
    out = ROOT / "artifacts" / f"motsynth_{precision}"
    manifest, _ = dataset.load_manifest()
    only = sys.argv[2:]
    scratch = os.environ.get("FRAME_FILE")
    for record in manifest["splits"]["development"]:
        sequence = record["sequence"]
        if only and sequence not in only:
            continue
        if scratch:  # Windows keeps the previous video's file open
            os.environ["FRAME_FILE"] = f"{scratch}.{sequence}"
        track.run_job(
            {
                "name": sequence,
                "sequence": sequence,
                "video": str(dataset.DATA / sequence / "video" / f"{sequence}.mp4"),
                "frames": dataset.FRAMES,
                "targets": [t["mask_track_id"] for t in record["targets"]],
                "precisions": [precision],
                "probe": False,
                "manifest": str(dataset.MANIFEST),
                "config": "configs/sam2.1/sam2.1_hiera_b+.yaml",
                "checkpoint": str(LOCAL / "sam2.1_hiera_base_plus.pt"),
                "image_size": 1024,
                "out": str(out),
                "deadline": time.time() + 3 * 3600,
                "producer": {
                    "name": "sam2.1_hiera_base_plus",
                    "revision": f"sam2 2b90b9f5; {precision}; local RTX 4050; "
                    "post-processing on, no CUDA extension",
                },
            }
        )
    print(json.dumps({"done": True}))


if __name__ == "__main__":
    main()
