"""The frozen manifest and MOTSynth ground truth. Standard library only."""

import hashlib
import json
import zlib
from pathlib import Path

from .masks import decode_counts, intervals

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "manifests" / "segmentation-v1.json"
DATA = ROOT / "data" / "motsynth"
FRAMES, HEIGHT, WIDTH = 1800, 1080, 1920


def load_manifest(path=MANIFEST):
    """Return (manifest, SHA-256 of its bytes)."""
    data = Path(path).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def find_sequence(manifest, sequence):
    """Return (split name, record)."""
    for split, records in manifest["splits"].items():
        for record in records:
            if record["sequence"] == sequence:
                return split, record
    raise KeyError(f"sequence {sequence} is not in the manifest")


def expected_header(manifest_sha256, record, target):
    """The prediction-header values that the manifest fixes for one unit."""
    return {
        "sequence": record["sequence"],
        "mask_track_id": target["mask_track_id"],
        "reference_frame": target["reference_frame"],
        "manifest_sha256": manifest_sha256,
        "video": {
            "bytes": record["video"]["bytes"],
            "crc32": record["video"]["zip_crc32"],
        },
    }


def read_mots_rows(path):
    """Yield (frame from 1, mask id, height, width, runs, encoded length, rle)."""
    for line in Path(path).read_text().splitlines():
        frame, mask_id, _, height, width, rle = line.split(" ", 5)
        runs, length = intervals(decode_counts(rle))
        yield int(frame), int(mask_id), int(height), int(width), runs, length, rle


def load_ground_truth(record, data=DATA):
    """List of {mask id: runs}, one per 0-based frame, after checking the file."""
    path = Path(data) / record["sequence"] / "mots" / "gt.txt"
    expected = record["annotation_files"]["mots/gt.txt"]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"ground truth for {record['sequence']} differs from manifest")
    frames = [{} for _ in range(FRAMES)]
    for frame, mask_id, _, _, runs, _, _ in read_mots_rows(path):
        frames[frame - 1][mask_id] = runs
    return frames


def video_identity(path):
    """The size and CRC-32 that the manifest records for a video."""
    crc, size = 0, 0
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            crc = zlib.crc32(block, crc)
            size += len(block)
    return {"bytes": size, "crc32": f"{crc:08x}"}
