"""Which prompt turns a matched face into the right body mask?

One frame per match, with SAM 2.1's image predictor, which is what the video
predictor does on the prompt frame. The strategy is chosen on calibration
characters and reported on evaluation characters. The truth is the mask of the
person whose face was matched, so recognition errors do not count here.
Needs PyTorch, SAM 2, PyAV. Output: artifacts/search/association.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
from photo_search import OUT, development, owner, video_path  # noqa: E402

from retro import dataset, masks, media, search  # noqa: E402

H, W = dataset.HEIGHT, dataset.WIDTH


def prompts(face, body):
    x, y, w, h = face
    head = [x + w / 2, y + h / 2]
    chest = [x + w / 2, min(H - 1, y + 2.0 * h)]
    box = [body[0], body[1], body[0] + body[2], body[1] + body[3]]
    points = np.array([head, chest], np.float32)
    labels = np.array([1, 1])
    return {
        "box": {"box": np.array(box, np.float32)},
        "points": {"point_coords": points, "point_labels": labels},
        "box_and_points": {
            "box": np.array(box, np.float32),
            "point_coords": points,
            "point_labels": labels,
        },
    }


def iou(mask, runs):
    flat = np.zeros(H * W, bool)
    for start, end in runs:
        flat[start:end] = True
    true = flat.reshape(W, H).T
    union = (mask | true).sum()
    return float((mask & true).sum() / union) if union else 0.0


def main():
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    report = json.loads((OUT / "recognition.json").read_text())
    matched = [q for q in report["queries"] if q["outcome"] == "matched"]
    records = {r["sequence"]: r for r in development()}
    truth = {s: dataset.load_ground_truth(r) for s, r in records.items()}
    frames = {}
    for sequence in records:
        wanted = {q["match_frame"] for q in matched if q["searched_video"] == sequence}
        for stamp, frame in media.frames(video_path(sequence)):
            if stamp.frame_index in wanted:
                frames[sequence, stamp.frame_index] = frame.to_ndarray(format="rgb24")
    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_b+.yaml",
        str(ROOT / "data" / "local" / "sam2.1_hiera_base_plus.pt"),
        device="cuda",
        apply_postprocessing=False,
    )
    predictor = SAM2ImagePredictor(model)
    rows = []
    for q in matched:
        sequence, k = q["searched_video"], q["match_frame"]
        who = owner(truth[sequence], k, q["face_box"])
        if who is None:
            continue
        runs = truth[sequence][k][who]
        row = {"character": q["character"], "split": q["split"], "video": sequence}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(frames[sequence, k])
            body = search.body_box(q["face_box"], W, H)
            for name, prompt in prompts(q["face_box"], body).items():
                found, scores, _ = predictor.predict(multimask_output=True, **prompt)
                row[name] = round(iou(found[int(np.argmax(scores))] > 0, runs), 3)
        row["true_box_height"] = masks.bounding_box(runs, H)[3]
        rows.append(row)
    summary = {}
    for split in ("calibration", "evaluation"):
        part = [r for r in rows if r["split"] == split]
        summary[split] = {
            name: {
                "matches": len(part),
                "mean_iou": round(float(np.mean([r[name] for r in part])), 3),
                "right_body": sum(r[name] >= 0.5 for r in part),
            }
            for name in ("box", "points", "box_and_points")
        }
    chosen = max(
        summary["calibration"], key=lambda n: summary["calibration"][n]["right_body"]
    )
    result = {"chosen_on_calibration": chosen, "summary": summary, "matches": rows}
    (OUT / "association.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"chosen_on_calibration": chosen, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
