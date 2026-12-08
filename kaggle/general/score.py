"""Score saved masks against the annotations. CPU only.

Usage: python score.py DATA OUT SAV_UTILS_DIR [--watch STOP_FILE]

J and F come from SAM 2's own evaluator (sav_dataset/utils/sav_benchmark.py).
As in DAVIS semi-supervised scoring, the first and last frames are skipped.
A frame with no saved mask counts as an empty prediction.
"""

import json
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def read_png(source):
    return np.array(Image.open(source))


def overlap(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def score_object(data, video, object_id, archive, frames, evaluator_class):
    """Metrics for one object of one video."""
    evaluator = evaluator_class()
    evaluator.objects_in_gt.add(1)  # frames where both are empty score 1
    counts = dict.fromkeys(("tp", "fp", "fn", "wrong_object", "absent", "visible"), 0)
    absent_masks, ious, shape = 0, [], None
    with zipfile.ZipFile(archive) as saved:
        names = set(saved.namelist())
        for index in range(1, frames - 1):
            path = data / "gt" / video / f"{index:05d}.png"
            annotation = read_png(path) if path.exists() else None
            name = f"{index:05d}.png"
            predicted = (
                read_png(BytesIO(saved.read(name))) > 0 if name in names else None
            )
            if annotation is not None:
                shape = annotation.shape
            elif predicted is not None:
                shape = predicted.shape
            if annotation is None:
                annotation = np.zeros(shape, np.uint8)
            true = annotation == object_id
            if predicted is None:
                predicted = np.zeros(true.shape, bool)
            evaluator.feed_frame(predicted.astype(np.uint8), true.astype(np.uint8))
            found = bool(predicted.any())
            value = overlap(predicted, true)
            if true.any():
                counts["visible"] += 1
                ious.append(value)
                if value >= 0.5:
                    counts["tp"] += 1
                else:
                    counts["fn"] += 1
                    counts["fp"] += found
            else:
                counts["absent"] += 1
                counts["fp"] += found
                absent_masks += found
            if found and value < 0.5:
                counts["wrong_object"] += any(
                    overlap(predicted, annotation == other) >= 0.5
                    for other in np.unique(annotation)
                    if other not in (0, object_id)
                )
    return {
        "video": video,
        "object": object_id,
        "scored_frames": max(frames - 2, 0),
        "j": float(np.mean(evaluator.object_iou[1]) * 100),
        "f": float(np.mean(evaluator.boundary_f[1]) * 100),
        "mean_iou_visible": float(np.mean(ious)) if ious else None,
        "absent_frames_with_mask": absent_masks,
        **counts,
    }


def pending(data, out):
    listing = json.loads((data / "videos.json").read_text())["videos"]
    videos = {v["video"]: v for v in listing}
    for archive in sorted((out / "preds").glob("*/*.zip")):
        arm = archive.parent.name
        result = out / "scores" / arm / f"{archive.stem}.json"
        if result.exists():
            continue
        video, object_id = archive.stem.rsplit("__", 1)
        yield arm, videos[video], int(object_id), archive, result


def score_all(data, out, evaluator_class):
    done = 0
    for arm, entry, object_id, archive, result in pending(data, out):
        row = score_object(
            data,
            entry["video"],
            object_id,
            archive,
            entry["frames"],
            evaluator_class,
        )
        row.update(arm=arm, set=entry["set"], j_and_f=(row["j"] + row["f"]) / 2)
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps(row))
        done += 1
        print(f"{arm} {entry['video']} {object_id}: J&F {row['j_and_f']:.1f}")
        sys.stdout.flush()
    return done


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, sys.argv[3])
    from sav_benchmark import Evaluator

    stop = Path(sys.argv[5]) if "--watch" in sys.argv else None
    while True:
        finished = stop is None or stop.exists()
        score_all(data, out, Evaluator)
        if finished:
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
