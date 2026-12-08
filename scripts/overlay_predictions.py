"""Stills of predicted masks against the ground truth (needs the project .venv).

Usage: python scripts/overlay_predictions.py PREDICTION_FILE...
Development sequences only. Writes artifacts/phase3/stills/<seq>_<target>.png
(ignored by Git; the pictures are MOTSynth material). Magenta is the prediction,
green outline is the true mask of the chosen target.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from overlay import outline, paint, sheet, to_array  # noqa: E402
from retro import dataset, masks, media, predictions  # noqa: E402
from retro.evaluate import A_MIN  # noqa: E402

OUT = dataset.ROOT / "artifacts" / "phase3" / "stills"
H, W = dataset.HEIGHT, dataset.WIDTH
CELL, LABEL = 480, 22
GREEN = np.array([0, 255, 0], np.uint8)


def iou(a, b):
    shared = masks.intersection(a, b)
    union = masks.area(a) + masks.area(b) - shared
    return shared / union if union else 0.0


def spread(frames, count):
    """Up to `count` frames spread evenly from first to last."""
    if len(frames) <= count:
        return list(frames)
    return [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]


def choose(truth, mask_id, k, records):
    """k, six frames where the target is visible, and the worst three errors."""
    visible, errors = [], []
    for index, record in enumerate(records):
        true = truth[index].get(mask_id, [])
        found = record["status"] == "visible_prediction"
        runs = masks.decode(record["rle"], H, W) if found else []
        if masks.area(true) >= A_MIN:
            visible.append(index)
            if iou(true, runs) < 0.5:
                errors.append((masks.area(true), index))
        elif not true and found:
            errors.append((masks.area(runs), index))
    worst = []
    for _, index in sorted(errors, reverse=True):
        if all(abs(index - other) > 40 for other in worst):
            worst.append(index)
        if len(worst) == 3:
            break
    return sorted({k, *spread(visible, 6), *worst})


def window(runs):
    """A square crop holding the masks, or the whole width if they are far apart."""
    x, y, width, height = masks.bounding_box(runs, H) if runs else (0, 0, W, H)
    side = max(200, round(1.5 * max(width, height)))
    if side > H:
        return 0, 0, W, H
    left = min(max(0, x + width // 2 - side // 2), W - side)
    top = min(max(0, y + height // 2 - side // 2), H - side)
    return left, top, side, side


def cell(image, true, predicted, text):
    left, top, width, height = window(sorted(true + predicted))
    crop = (slice(top, top + height), slice(left, left + width))
    painted = paint(image[crop], to_array(predicted)[crop]) if predicted else None
    painted = image[crop].copy() if painted is None else painted
    if true:
        painted[outline(to_array(true))[crop]] = GREEN
    picture = Image.fromarray(painted)
    picture.thumbnail((CELL, CELL))
    if max(picture.size) < CELL:
        factor = CELL / max(picture.size)
        size = (round(picture.width * factor), round(picture.height * factor))
        picture = picture.resize(size, Image.Resampling.NEAREST)
    out = Image.new("RGB", (CELL, CELL + LABEL), "black")
    out.paste(picture, (0, LABEL))
    ImageDraw.Draw(out).text((6, 5), text, fill="white")
    return out


def main():
    manifest, _ = dataset.load_manifest()
    units = {}
    for path in map(Path, sys.argv[1:]):
        header, records = predictions.read(path)
        split, record = dataset.find_sequence(manifest, header["sequence"])
        if split != "development":
            raise SystemExit(f"{path.name}: only development sequences are drawn")
        units.setdefault(record["sequence"], []).append((header, records, record))
    OUT.mkdir(parents=True, exist_ok=True)
    for sequence, items in units.items():
        truth = dataset.load_ground_truth(items[0][2])
        picks = {
            header["mask_track_id"]: choose(
                truth, header["mask_track_id"], header["reference_frame"], records
            )
            for header, records, _ in items
        }
        wanted = set().union(*picks.values())
        video = dataset.DATA / sequence / "video" / f"{sequence}.mp4"
        kept = {
            time.frame_index: frame.to_ndarray(format="rgb24")
            for time, frame in media.frames(video)
            if time.frame_index in wanted
        }
        for header, records, _ in items:
            mask_id = header["mask_track_id"]
            cells = []
            for index in picks[mask_id]:
                true = truth[index].get(mask_id, [])
                item = records[index]
                found = item["status"] == "visible_prediction"
                runs = masks.decode(item["rle"], H, W) if found else []
                state = "visible" if masks.area(true) >= A_MIN else "absent"
                state = "tiny" if true and state == "absent" else state
                score = f"IoU {iou(true, runs):.2f}" if true and found else ""
                tag = "  PROMPT" if index == header["reference_frame"] else ""
                said = {"visible_prediction": "mask", "not_visible_prediction": "none"}
                text = (
                    f"{sequence} id {mask_id} frame {index}{tag}  truth: {state}  "
                    f"model: {said.get(item['status'], item['status'])}  {score}"
                )
                cells.append(cell(kept[index], true, runs, text))
            sheet(cells, 4, OUT / f"{sequence}_{mask_id}.png")
            print(f"wrote {sequence}_{mask_id}.png ({len(cells)} frames)")


if __name__ == "__main__":
    main()
