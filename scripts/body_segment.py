"""Pick the body that owns the matched face by segmenting the picture, not guessing.

Usage: GPU_PYTHON scripts/body_segment.py [CHECKPOINT]
For every correctly matched query: run SAM 2.1's automatic mask generator on the
match frame, take the person-shaped mask that holds the face, and score it against
the queried character's true mask. The same score is computed for the mask the
tracker started from (box and points from the face geometry), from the saved track.
The selection rule was fixed before looking at any result.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle" / "phase3")]

from retro import dataset, masks, media, predictions  # noqa: E402

OUT = ROOT / "artifacts" / "search"
H, W = dataset.HEIGHT, dataset.WIDTH


def runs_of(mask):
    columns = np.flatnonzero(mask.any(axis=0))
    if not columns.size:
        return []
    left, right = int(columns[0]), int(columns[-1]) + 1
    flat = mask[:, left:right].ravel(order="F").astype(np.int8)
    edges = np.flatnonzero(np.diff(flat, prepend=0, append=0))
    return (edges + left * mask.shape[0]).reshape(-1, 2).tolist()


def person_mask(candidates, face):
    """The person-shaped mask holding the face: fixed rule, highest predicted IoU."""
    fx, fy, fw, fh = face
    cx, cy = fx + fw / 2, fy + fh / 2
    best, score = None, -1.0
    for c in candidates:
        x, y, w, h = c["bbox"]
        if not (x <= cx <= x + w and y <= cy <= y + h):
            continue
        if not (2.5 * fh <= h <= 9 * fh) or w > h:
            continue
        if abs(y - fy) > fh:
            continue
        if c["predicted_iou"] > score:
            best, score = c, c["predicted_iou"]
    return best


def iou(a, b):
    shared = masks.intersection(a, b)
    union = masks.area(a) + masks.area(b) - shared
    return shared / union if union else 0.0


def main():
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    checkpoint = sys.argv[1] if len(sys.argv) > 1 else str(
        ROOT / "data/local/sam2.1_hiera_base_plus.pt"
    )
    model = build_sam2("configs/sam2.1/sam2.1_hiera_b+.yaml", checkpoint, device="cuda")
    generator = SAM2AutomaticMaskGenerator(
        model, points_per_side=24, points_per_batch=32,
        pred_iou_thresh=0.7, stability_score_thresh=0.85, min_mask_region_area=300,
    )
    report = json.loads((OUT / "recognition.json").read_text())
    manifest, _ = dataset.load_manifest()
    records = {r["sequence"]: r for r in manifest["splits"]["development"]}
    todo = [
        q for q in report["queries"]
        if q["outcome"] == "matched" and q["result"] == "correct"
    ]
    rows = []
    for sequence in sorted({q["searched_video"] for q in todo}):
        queries = [q for q in todo if q["searched_video"] == sequence]
        truth = dataset.load_ground_truth(records[sequence])
        wanted = {q["match_frame"] for q in queries}
        frames = {}
        path = dataset.DATA / sequence / "video" / f"{sequence}.mp4"
        for stamp, frame in media.frames(path):
            if stamp.frame_index in wanted:
                frames[stamp.frame_index] = frame.to_ndarray(format="rgb24")
        for q in queries:
            name = f"q_{q['character']}_in_{sequence}"
            k, who = q["match_frame"], int(q["character"].split("_")[1])
            true = truth[k].get(who, [])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                found = generator.generate(frames[k])
            pick = person_mask(found, q["face_box"])
            new = iou(runs_of(pick["segmentation"]), true) if pick else 0.0
            row = {"query": name, "split": q["split"], "new_iou": round(new, 3),
                   "candidates": len(found), "found": pick is not None}
            track = OUT / "tracks" / f"{name}.jsonl"
            if track.exists():
                head, items = predictions.read(track)
                tracked = predictions.validate(
                    head, items, expected={}, frame_count=len(items), height=H, width=W
                )
                row["current_iou"] = round(iou(tracked[k].runs or [], true), 3)
            rows.append(row)
            print(json.dumps(row), flush=True)
    (OUT / "body_segment.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
