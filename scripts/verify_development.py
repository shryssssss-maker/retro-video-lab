"""Phase 2 checks on the two development sequences (needs the project .venv).

Usage: python scripts/verify_development.py
Reads development sequences only. Writes artifacts/phase2/verification.json and
the sanity-check prediction files (both ignored by Git). The scores it produces
come from ground truth fed back to the evaluator; they are not model results.
"""

import ctypes
import hashlib
import json
import platform
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from evaluate import score_files  # noqa: E402
from pycocotools import mask as coco  # noqa: E402

from retro import dataset, masks, media, mp4_index, predictions  # noqa: E402

OUT = dataset.ROOT / "artifacts" / "phase2"
SPLIT = "development"


def video_path(sequence):
    return dataset.DATA / sequence / "video" / f"{sequence}.mp4"


def peak_memory_bytes():
    """Peak working set of this process (Windows); None elsewhere."""
    if platform.system() != "Windows":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in "peak ws a b c d e f".split()
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    call = ctypes.windll.psapi.GetProcessMemoryInfo
    call.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not call(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return counters.peak


def decode_one(sequence):
    """Child process: decode every frame to RGB, so peak memory is decoding only."""
    started = time.perf_counter()
    times = []
    for stamp, frame in media.frames(video_path(sequence)):
        frame.to_ndarray(format="rgb24")
        times.append((stamp.pts, stamp.time_base, stamp.relative_time_us))
    print(
        json.dumps(
            {
                "frames": len(times),
                "seconds": round(time.perf_counter() - started, 1),
                "peak_process_bytes": peak_memory_bytes(),
                "pts": [t[0] for t in times],
                "time_base": [times[0][1].numerator, times[0][1].denominator],
                "t_us": [t[2] for t in times],
            }
        )
    )


def check_video(record):
    sequence = record["sequence"]
    path = video_path(sequence)
    identity = dataset.video_identity(path)
    expected = {
        "bytes": record["video"]["bytes"],
        "crc32": record["video"]["zip_crc32"],
    }
    child = subprocess.run(
        [sys.executable, __file__, "--decode", sequence],
        capture_output=True,
        text=True,
        check=True,
    )
    decoded = json.loads(child.stdout)
    base = Fraction(*decoded["time_base"])
    from_tables = mp4_index.presentation_times(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {
        "sha256": digest,
        "matches_manifest": identity == expected,
        "decoded_frames": decoded["frames"],
        "time_base": decoded["time_base"],
        "first_pts": decoded["pts"][0],
        "decoder_equals_sample_tables": [p * base for p in decoded["pts"]]
        == from_tables,
        "every_frame_is_n_times_50ms": decoded["t_us"]
        == [n * 50_000 for n in range(decoded["frames"])],
        "decode_to_rgb_seconds": decoded["seconds"],
        "peak_process_bytes": decoded["peak_process_bytes"],
    }
    return result, decoded


def check_masks(record):
    """pycocotools against the project's run-length code, on every mask."""
    path = dataset.DATA / record["sequence"] / "mots" / "gt.txt"
    count = disagreements = 0
    for _, _, height, width, runs, _, rle in dataset.read_mots_rows(path):
        array = coco.decode({"size": [height, width], "counts": rle.encode()})
        column = np.concatenate(([0], array.ravel(order="F"), [0])).astype(np.int8)
        edges = np.flatnonzero(np.diff(column))
        same = np.array_equal(edges, np.asarray(runs).ravel())
        count += 1
        disagreements += not (same and masks.encode(runs, height, width) == rle)
    return {"masks": count, "disagreements": disagreements}


def sanity_files(manifest_sha, record, decoded, truth, folder, other):
    """Prediction files made from ground truth: the target, or another subject."""
    paths = []
    for target in record["targets"]:
        target_id = target["mask_track_id"]
        rows = []
        for index, objects in enumerate(truth):
            runs = objects.get(target_id)
            if other:
                rest = [r for i, r in objects.items() if i != target_id]
                runs = max(rest, key=masks.area, default=None)
            row = {
                "frame": index,
                "pts": decoded["pts"][index],
                "t_us": decoded["t_us"][index],
                "status": "visible_prediction" if runs else "not_visible_prediction",
            }
            if runs:
                row["rle"] = masks.encode(runs, dataset.HEIGHT, dataset.WIDTH)
            rows.append(row)
        header = {
            "format": predictions.FORMAT,
            **dataset.expected_header(manifest_sha, record, target),
            "time_base": decoded["time_base"],
            "target_source": "manual_prompt",
            "producer": {
                "name": "ground-truth-sanity-check",
                "revision": "other-subject" if other else "target",
            },
        }
        path = folder / f"{record['sequence']}_{target_id}.jsonl"
        predictions.write(path, header, rows)
        paths.append(path)
    return paths


def main():
    manifest, manifest_sha = dataset.load_manifest()
    report = {"manifest_sha256": manifest_sha, "videos": {}, "masks": {}}
    files = {"target": [], "other_subject": []}
    for record in manifest["splits"][SPLIT]:
        sequence = record["sequence"]
        report["videos"][sequence], decoded = check_video(record)
        print(sequence, "video", report["videos"][sequence], flush=True)
        report["masks"][sequence] = check_masks(record)
        print(sequence, "masks", report["masks"][sequence], flush=True)
        truth = dataset.load_ground_truth(record)
        for name in files:
            folder = OUT / "sanity" / name
            folder.mkdir(parents=True, exist_ok=True)
            files[name] += sanity_files(
                manifest_sha, record, decoded, truth, folder, name != "target"
            )
    for name, paths in files.items():
        scores = score_files(paths, SPLIT)
        whole = scores["aggregate"]["segments"]["all"]
        report[f"evaluator_on_{name}"] = {
            "units": scores["units_scored"],
            "counts": whole["counts"],
            "micro": whole["micro"],
            "runs": scores["aggregate"]["runs"],
        }
        print(name, json.dumps(report[f"evaluator_on_{name}"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--decode"]:
        decode_one(sys.argv[2])
    else:
        main()
