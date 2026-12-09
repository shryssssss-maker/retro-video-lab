"""Clothing-colour similarity of each tracked mask to the matched body.

Usage: python scripts/appearance.py        (CPU; needs tracks under artifacts/search/tracks)
For every matched query with a track, the reference is the mean colour histogram
of the mask around the match frame; each sampled frame gets the histogram
intersection of its mask with that reference. Writes artifacts/search/appearance.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retro import dataset, media, predictions  # noqa: E402

OUT = ROOT / "artifacts" / "search"
H, W = dataset.HEIGHT, dataset.WIDTH
STRIDE = 5
NEAR = 15  # frames around the match used for the reference


def histogram(rgb, runs, height=H, width=W):
    flat = np.zeros(height * width, dtype=bool)
    for start, end in runs:
        flat[start:end] = True
    mask = flat.reshape(width, height).T
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = Image.fromarray(rgb[y0:y1, x0:x1]).convert("HSV")
    hsv = np.asarray(crop)[mask[y0:y1, x0:x1]]
    h = hsv[:, 0].astype(int) * 12 // 256
    s = hsv[:, 1].astype(int) * 4 // 256
    v = hsv[:, 2].astype(int) * 4 // 256
    counts = np.bincount(h * 16 + s * 4 + v, minlength=192).astype(float)
    return counts / counts.sum()


def smooth(sims, count):
    """{frame: similarity} for every frame: median of the 5 nearest samples."""
    points = sorted((int(f), v) for f, v in sims.items())
    if not points:
        return {}
    out = {}
    for frame in range(count):
        nearest = sorted(points, key=lambda p: abs(p[0] - frame))[:5]
        values = sorted(v for _, v in nearest)
        out[frame] = values[len(values) // 2]
    return out


def similarities(video_path, frames, match, height, width):
    """{frame: colour similarity to the body around the match} for sampled frames."""
    hists = {}
    for stamp, frame in media.frames(video_path):
        index = stamp.frame_index
        if index % STRIDE or not frames[index].runs:
            continue
        hist = histogram(frame.to_ndarray(format="rgb24"), frames[index].runs, height, width)
        if hist is not None:
            hists[index] = hist
    near = [h for f, h in hists.items() if abs(f - match) <= NEAR]
    if not near:
        return {}
    ref = np.mean(near, axis=0)
    return {f: float(np.minimum(h, ref).sum()) for f, h in hists.items()}


def main():
    report = json.loads((OUT / "recognition.json").read_text())
    wanted = {}
    for q in report["queries"]:
        name = f"q_{q['character']}_in_{q['searched_video']}"
        path = OUT / "tracks" / f"{name}.jsonl"
        if q["outcome"] == "matched" and path.exists():
            header, items = predictions.read(path)
            frames = predictions.validate(
                header, items, expected={}, frame_count=len(items), height=H, width=W
            )
            wanted.setdefault(q["searched_video"], []).append(
                (name, q["match_frame"], q["split"], frames)
            )
    result = {}
    for sequence, queries in wanted.items():
        hists = {name: {} for name, *_ in queries}
        path = dataset.DATA / sequence / "video" / f"{sequence}.mp4"
        for stamp, frame in media.frames(path):
            index = stamp.frame_index
            if index % STRIDE:
                continue
            rgb = None
            for name, match, _, frames in queries:
                runs = frames[index].runs
                if not runs:
                    continue
                if rgb is None:
                    rgb = frame.to_ndarray(format="rgb24")
                hist = histogram(rgb, runs)
                if hist is not None:
                    hists[name][index] = hist
        for name, match, split, _ in queries:
            near = [h for f, h in hists[name].items() if abs(f - match) <= NEAR]
            if not near:
                result[name] = {"split": split, "sims": {}}
                continue
            ref = np.mean(near, axis=0)
            result[name] = {
                "split": split,
                "sims": {
                    str(f): round(float(np.minimum(h, ref).sum()), 4)
                    for f, h in hists[name].items()
                },
            }
        print(sequence, "done", flush=True)
    (OUT / "appearance.json").write_text(json.dumps(result))
    print(len(result), "queries")


if __name__ == "__main__":
    main()
