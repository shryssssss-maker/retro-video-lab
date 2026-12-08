"""Overlay stills for the visual alignment check (needs the project .venv).

Usage: python scripts/overlay.py
Development sequences only. Writes to artifacts/overlay/ (ignored by Git; the
pictures are MOTSynth material, CC BY-NC-SA 3.0):

  <seq>_<target>.png   crops of one target at six frames, mask drawn on top
  <seq>_full.jpg       one whole frame with every mask and its ID
  <seq>_offsets.png    one moving subject with the mask taken 3 frames early,
                       on time and 3 frames late, to show what misalignment is
  edge_offsets.json    how strongly mask outlines sit on image edges, by offset
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from retro import dataset, masks, media  # noqa: E402

OUT = dataset.ROOT / "artifacts" / "overlay"
H, W = dataset.HEIGHT, dataset.WIDTH
CELL, LABEL = 480, 22
COLOUR = np.array([255, 0, 255], np.float32)
OFFSETS = range(-3, 4)
SAMPLE_EVERY, MIN_AREA, MIN_SHIFT = 10, 1024, 6


def to_array(runs):
    flat = np.zeros(H * W, bool)
    for start, end in runs:
        flat[start:end] = True
    return flat.reshape(W, H).T


def outline(mask):
    """Mask pixels with at least one of four neighbours outside the mask."""
    padded = np.pad(mask, 1)
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return mask & ~inner


def paint(image, mask):
    out = image.astype(np.float32)
    out[mask] = 0.8 * out[mask] + 0.2 * COLOUR
    out[outline(mask)] = COLOUR
    return out.astype(np.uint8)


def square_around(runs):
    x, y, width, height = masks.bounding_box(runs, H)
    side = min(H, max(120, round(1.6 * max(width, height))))
    left = min(max(0, x + width // 2 - side // 2), W - side)
    top = min(max(0, y + height // 2 - side // 2), H - side)
    return left, top, side


def cell(image, runs, window, text):
    left, top, side = window
    mask = to_array(runs) if runs else np.zeros((H, W), bool)
    crop = (slice(top, top + side), slice(left, left + side))
    picture = Image.fromarray(paint(image[crop], mask[crop]))
    picture = picture.resize((CELL, CELL), Image.Resampling.NEAREST)
    out = Image.new("RGB", (CELL, CELL + LABEL), "black")
    out.paste(picture, (0, LABEL))
    ImageDraw.Draw(out).text((6, 5), text, fill="white")
    return out


def sheet(cells, columns, path):
    rows = (len(cells) + columns - 1) // columns
    out = Image.new("RGB", (columns * CELL, rows * (CELL + LABEL)), "gray")
    for n, picture in enumerate(cells):
        out.paste(picture, ((n % columns) * CELL, (n // columns) * (CELL + LABEL)))
    out.save(path)


def chosen_frames(truth, target):
    """First, quarter points, middle and last visible frame, plus k."""
    visible = [
        f
        for f, objects in enumerate(truth)
        if masks.area(objects.get(target["mask_track_id"], [])) >= 100
    ]
    n = len(visible)
    picks = {visible[0], visible[n // 4], visible[n // 2], visible[3 * n // 4]}
    return sorted(picks | {visible[-1], target["reference_frame"]})


def moving_subjects(truth, frame):
    """Large subjects present at all offsets whose box moves between them."""
    for mask_id, runs in truth[frame].items():
        if masks.area(runs) < MIN_AREA:
            continue
        if any(mask_id not in truth[frame + d] for d in OFFSETS):
            continue
        first = masks.bounding_box(truth[frame + OFFSETS[0]][mask_id], H)
        last = masks.bounding_box(truth[frame + OFFSETS[-1]][mask_id], H)
        shift = abs(first[0] + first[2] / 2 - last[0] - last[2] / 2) + abs(
            first[1] + first[3] / 2 - last[1] - last[3] / 2
        )
        if shift >= MIN_SHIFT:
            yield mask_id, shift


def edge_scores(gradient, truth, frame, mask_id):
    scores = []
    for offset in OFFSETS:
        edge = outline(to_array(truth[frame + offset][mask_id]))
        scores.append(float(gradient[edge].mean()))
    return scores


def process(record):
    sequence = record["sequence"]
    truth = dataset.load_ground_truth(record)
    picks = {t["mask_track_id"]: chosen_frames(truth, t) for t in record["targets"]}
    wanted = set().union(*picks.values())
    full_frame = record["targets"][0]["reference_frame"]
    wanted.add(full_frame)
    kept, scores = {}, []
    fastest = (0, None, None, None)  # shift, frame, mask id, picture
    path = dataset.DATA / sequence / "video" / f"{sequence}.mp4"
    for stamp, frame in media.frames(path):
        index = stamp.frame_index
        sampled = index % SAMPLE_EVERY == 5 and 3 <= index < dataset.FRAMES - 3
        if not (sampled or index in wanted):
            continue
        image = frame.to_ndarray(format="rgb24")
        if index in wanted:
            kept[index] = (image, stamp.relative_time_us / 1e6)
        if not sampled:
            continue
        grey = image.astype(np.float32).mean(axis=2)
        gradient = np.hypot(*np.gradient(grey))
        for mask_id, shift in moving_subjects(truth, index):
            scores.append(edge_scores(gradient, truth, index, mask_id))
            if shift > fastest[0]:
                fastest = (shift, index, mask_id, image)

    for target in record["targets"]:
        mask_id = target["mask_track_id"]
        cells = []
        for index in picks[mask_id]:
            image, seconds = kept[index]
            runs = truth[index].get(mask_id)
            tag = "  reference k" if index == target["reference_frame"] else ""
            text = f"{sequence}  id {mask_id}  frame {index}  {seconds:.2f} s{tag}"
            cells.append(cell(image, runs, square_around(runs), text))
        sheet(cells, 3, OUT / f"{sequence}_{mask_id}.png")

    image, seconds = kept[full_frame]
    painted = image
    for runs in truth[full_frame].values():
        painted = paint(painted, to_array(runs))
    picture = Image.fromarray(painted)
    draw = ImageDraw.Draw(picture)
    draw.text((10, 10), f"{sequence}  frame {full_frame}  {seconds:.2f} s", "white")
    for mask_id, runs in truth[full_frame].items():
        x, y, _, _ = masks.bounding_box(runs, H)
        draw.text((x, max(0, y - 11)), str(mask_id), fill="yellow")
    picture.save(OUT / f"{sequence}_full.jpg", quality=92)

    _, index, mask_id, image = fastest
    if index is not None:
        window = square_around(truth[index][mask_id])
        sheet(
            [
                cell(
                    image,
                    truth[index + offset][mask_id],
                    window,
                    f"{sequence}  id {mask_id}  picture {index}  mask {index + offset}"
                    f"  ({offset:+d})",
                )
                for offset in (-3, 0, 3)
            ],
            3,
            OUT / f"{sequence}_offsets.png",
        )

    table = np.array(scores)
    return {
        "subject_instances": len(table),
        "mean_edge_strength": {
            str(o): round(float(v), 3) for o, v in zip(OFFSETS, table.mean(axis=0))
        },
        "share_where_offset_is_best": {
            str(o): round(float((table.argmax(axis=1) == n).mean()), 3)
            for n, o in enumerate(OFFSETS)
        },
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, _ = dataset.load_manifest()
    report = {r["sequence"]: process(r) for r in manifest["splits"]["development"]}
    (OUT / "edge_offsets.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    for path in sorted(OUT.iterdir()):
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    main()
