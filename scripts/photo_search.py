"""Photo search on computer-generated characters (MOTSynth development videos).

    index      detect and embed faces in the development videos (CPU)
    evaluate   build the portrait library, calibrate, measure recognition (CPU)
    track      follow each match with SAM 2 from an estimated body box (GPU)
    query      one portrait image against one video, end to end

Needs OpenCV, PyAV and NumPy, and PyTorch with SAM 2 for tracking. The match is
decided from the reference image alone (retro/search.py). Ground truth is used
only afterwards, to score. Output: artifacts/search/ (ignored by Git).
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_SIDE = 2000  # longest side the face detector looks at (1920 x 1080 video is untouched)
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle" / "phase3")]

import numpy as np  # noqa: E402

from retro import dataset, masks, media, search, verification  # noqa: E402
from retro.evaluate import aggregate, score_unit  # noqa: E402

OUT = ROOT / "artifacts" / "search"
FACES = ROOT / "data" / "local" / "face"
SEED = 20261209
H, W = dataset.HEIGHT, dataset.WIDTH
STRIDE = 2  # frames between face detections
MIN_FACE = 24  # pixels high; smaller faces are not matched
PORTRAIT_FACE = 40  # pixels high; smaller faces cannot enter the library
PORTRAIT_COUNT = 10  # sightings a character needs to enter the library
EXCLUDE = 40  # frames around the portrait that may not be searched (2 s)
TARGET_FAR = 0.01  # false accepts allowed on calibration chains
SCOPE = (
    "Computer-generated characters only. Portraits are crops from the same "
    "recording they are searched in (no independent renders exist); frames "
    "within 2 s of the portrait are not searched. Not validated on real footage."
)


class FaceModels:
    """YuNet detection and SFace embedding through OpenCV (replaceable)."""

    def __init__(self, folder=FACES):
        import cv2

        self.cv2 = cv2
        self.detector = cv2.FaceDetectorYN.create(
            str(Path(folder) / "yunet.onnx"), "", (320, 320), 0.8, 0.3
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(Path(folder) / "sface.onnx"), ""
        )

    def detect(self, bgr):
        # The detector misses faces in very large pictures (phone photos), so
        # look at a copy no larger than MAX_SIDE and map the result back.
        shrink = min(1.0, MAX_SIDE / max(bgr.shape[:2]))
        image = bgr if shrink == 1.0 else self.cv2.resize(bgr, None, fx=shrink, fy=shrink)
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        found = self.detector.detect(image)[1]
        if found is None:
            return []
        rows = []
        for row in found:
            row = row.copy()
            row[:14] /= shrink
            rows.append(row)
        return rows

    def embed(self, bgr, row):
        aligned = self.recognizer.alignCrop(bgr, row)
        return search.unit(float(v) for v in self.recognizer.feature(aligned)[0])

    def portrait(self, bgr):
        """Embedding of the most confident face in a reference image, or None."""
        # A tight crop gives the detector no context: pad and enlarge it first.
        scale = max(1.0, 320 / max(bgr.shape[:2]))
        image = self.cv2.resize(bgr, None, fx=scale, fy=scale)
        pad = max(image.shape[:2]) // 4
        image = self.cv2.copyMakeBorder(
            image, pad, pad, pad, pad, self.cv2.BORDER_CONSTANT
        )
        rows = self.detect(image)
        if not rows:
            return None
        return self.embed(image, max(rows, key=lambda r: r[-1]))


def video_path(sequence):
    return dataset.DATA / sequence / "video" / f"{sequence}.mp4"


def development():
    manifest, _ = dataset.load_manifest()
    return manifest["splits"]["development"]


def index_video(path, models, stride=STRIDE):
    found = []
    for stamp, frame in media.frames(path):
        if stamp.frame_index % stride:
            continue
        bgr = frame.to_ndarray(format="bgr24")
        for row in models.detect(bgr):
            x, y, w, h = (int(round(float(v))) for v in row[:4])
            x, y = max(x, 0), max(y, 0)
            w, h = min(w, bgr.shape[1] - x), min(h, bgr.shape[0] - y)
            if h < MIN_FACE or w < 1:
                continue
            found.append(
                {
                    "frame": stamp.frame_index,
                    "box": [x, y, w, h],
                    "score": round(float(row[-1]), 4),
                    "embedding": [round(v, 5) for v in models.embed(bgr, row)],
                }
            )
    return found


def load_faces(sequence):
    rows = json.loads((OUT / f"faces_{sequence}.json").read_text())
    return [
        search.Face(r["frame"], tuple(r["box"]), r["score"], tuple(r["embedding"]))
        for r in rows
    ]


def owner(truth, frame, box):
    """Ground truth, for scoring only: whose visible mask holds the face."""
    x, y, w, h = box
    area = [(c * H + y, c * H + y + h) for c in range(x, x + w)]
    best, found = 0.5 * w * h, None
    for mask_id, runs in truth[frame].items():
        shared = masks.intersection(area, runs)
        if shared >= best:
            best, found = shared, mask_id
    return found


def crop(bgr, box):
    x, y, w, h = box
    left, top = max(0, x - w // 2), max(0, y - h // 2)
    return bgr[top : y + h + h // 2, left : x + w + w // 2]


def frame_at(path, index):
    for stamp, frame in media.frames(path):
        if stamp.frame_index == index:
            return frame.to_ndarray(format="bgr24")
    raise ValueError(f"no frame {index}")


def build_library(faces, owners):
    """Characters with enough large sightings; the portrait is the largest."""
    seen = {}
    for sequence, items in faces.items():
        for face, who in zip(items, owners[sequence]):
            if who is not None and face.box[3] >= PORTRAIT_FACE:
                seen.setdefault((sequence, who), []).append(face)
    library = {}
    for key, items in sorted(seen.items()):
        if len(items) >= PORTRAIT_COUNT:
            library[key] = max(items, key=lambda f: (f.box[3] * f.score, -f.frame))
    return library


def searchable(faces, portrait_frame):
    return [f for f in faces if abs(f.frame - portrait_frame) > EXCLUDE]


def chain_trials(reference, faces, owners, who):
    """(chain similarity, is the queried character) for every face chain."""
    labels = {(f.frame, f.box): o for f, o in zip(faces["all"], owners)}
    trials = []
    for chain in search.chains(faces["search"]):
        if len(chain) < 2:
            continue
        values = sorted(
            (search.similarity(reference, f.embedding) for f in chain), reverse=True
        )[:3]
        names = [labels[f.frame, f.box] for f in chain]
        trials.append(
            (sum(values) / len(values), max(set(names), key=names.count) == who)
        )
    return trials


def evaluate():
    import cv2

    models = FaceModels()
    records = {r["sequence"]: r for r in development()}
    truth = {s: dataset.load_ground_truth(r) for s, r in records.items()}
    faces = {s: load_faces(s) for s in records}
    owners = {
        s: [owner(truth[s], f.frame, f.box) for f in items]
        for s, items in faces.items()
    }
    library = build_library(faces, owners)
    if len(library) < 4:
        raise SystemExit(f"only {len(library)} characters have large enough faces")
    order = sorted(
        library, key=lambda k: hashlib.sha256(f"{SEED}:{k}".encode()).hexdigest()
    )
    calibration, held = order[: len(order) // 2], order[len(order) // 2 :]

    portraits = {}
    (OUT / "portraits").mkdir(parents=True, exist_ok=True)
    for sequence in records:
        wanted = {library[k].frame: k for k in library if k[0] == sequence}
        for stamp, frame in media.frames(video_path(sequence)):
            if stamp.frame_index not in wanted:
                continue
            for key in (k for k in library if k[0] == sequence):
                if library[key].frame == stamp.frame_index:
                    image = crop(frame.to_ndarray(format="bgr24"), library[key].box)
                    path = OUT / "portraits" / f"{key[0]}_{key[1]}.png"
                    cv2.imwrite(str(path), image)
                    # the query is computed from the saved image, nothing else
                    portraits[key] = models.portrait(cv2.imread(str(path)))

    def pool(key, sequence):
        kept = (
            searchable(faces[sequence], library[key].frame)
            if sequence == key[0]
            else faces[sequence]
        )
        return {"all": faces[sequence], "search": kept}

    (OUT / "references.json").write_text(
        json.dumps(
            {f"{k[0]}_{k[1]}": v for k, v in portraits.items() if v is not None}
        )
    )

    trials = []
    for key in calibration:
        if portraits[key] is None:
            continue
        for sequence in records:
            trials += chain_trials(
                portraits[key],
                pool(key, sequence),
                owners[sequence],
                key[1] if sequence == key[0] else None,
            )
    accept = verification.threshold_for_far(trials, TARGET_FAR)

    queries, test_trials = [], []
    for key in order:
        split = "calibration" if key in calibration else "evaluation"
        for sequence in records:
            present = sequence == key[0]
            where = pool(key, sequence)
            decision = search.search(portraits[key], where["search"], accept)
            if split == "evaluation" and portraits[key] is not None:
                test_trials += chain_trials(
                    portraits[key],
                    where,
                    owners[sequence],
                    key[1] if present else None,
                )
            row = {
                "character": f"{key[0]}_{key[1]}",
                "split": split,
                "searched_video": sequence,
                "character_present": present,
                "portrait_frame": library[key].frame,
                "portrait_face_pixels": library[key].box[3],
                "portrait_face_found": portraits[key] is not None,
                "outcome": decision.outcome,
                "reason": decision.reason,
                "similarity": decision.similarity,
                "support": decision.support,
            }
            if decision.outcome == "matched":
                who = owner(truth[sequence], decision.frame, list(decision.box))
                right = present and who == key[1]
                body = search.body_box(decision.box, W, H)
                runs = truth[sequence][decision.frame].get(key[1], [])
                row.update(
                    result="correct" if right else "wrong",
                    match_frame=decision.frame,
                    face_box=list(decision.box),
                    estimated_body_box=body,
                    body_box_iou_with_truth=(
                        round(search.overlaps(body, masks.bounding_box(runs, H)), 3)
                        if right and runs
                        else None
                    ),
                )
            else:
                row["result"] = "inconclusive" if present else "correct_rejection"
            queries.append(row)

    detection = {}
    for sequence in records:
        have = {(f.frame, o) for f, o in zip(faces[sequence], owners[sequence])}
        total = hit = 0
        for frame in range(0, dataset.FRAMES, STRIDE):
            for mask_id, runs in truth[sequence][frame].items():
                if masks.bounding_box(runs, H)[3] >= 7 * MIN_FACE:
                    total += 1
                    hit += (frame, mask_id) in have
        detection[sequence] = {
            "large_person_sightings": total,
            "with_a_usable_face": hit,
        }

    def tally(split, present):
        rows = [
            q
            for q in queries
            if q["split"] == split and q["character_present"] == present
        ]
        counts = {}
        for q in rows:
            counts[q["result"]] = counts.get(q["result"], 0) + 1
        return {"queries": len(rows), **counts}

    report = {
        "scope": SCOPE,
        "detector": "OpenCV YuNet 2023mar",
        "embedder": "OpenCV SFace 2021dec",
        "library_size": len(library),
        "calibration_characters": len(calibration),
        "evaluation_characters": len(held),
        "accept_threshold": round(accept, 4),
        "calibration_trials": len(trials),
        "evaluation_chain_eer": round(verification.eer(test_trials), 4),
        "identification_evaluation": {
            "character_present": tally("evaluation", True),
            "character_absent": tally("evaluation", False),
        },
        "identification_calibration": {
            "character_present": tally("calibration", True),
            "character_absent": tally("calibration", False),
        },
        "face_availability": detection,
        "queries": queries,
    }
    (OUT / "recognition.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "queries"}, indent=1))


class Segmenter:
    """SAM 2 behind retro.pipeline.Tracker; swap this class to change model."""

    name = "sam2.1_hiera_base_plus"

    def __init__(self, checkpoint, precision="bfloat16"):
        import track

        self.track_module = track
        self.model = track.Sam2Tracker("configs/sam2.1/sam2.1_hiera_b+.yaml", checkpoint)
        self.precision = precision
        self.revision = f"sam2 2b90b9f5; {precision}; local"
        self.store = None
        self.points = None  # set per job from the matched face

    def track(self, job, video):
        from sam2_frames import FrameStore

        if self.store is None or self.store[0] != video.path:
            frames = FrameStore.from_video(
                video.path, self.model.image_size, len(video.times)
            )
            self.store = (video.path, frames)
            self.model.use_frames(frames)
        x, y, w, h = job.box
        for index, mask, _ in self.model.track(
            [x, y, x + w, y + h],
            job.reference_frame,
            self.precision,
            points=self.points,
        ):
            yield index, self.track_module.mask_runs(mask)


def follow(segmenter, sequence_path, name, frame, body, face):
    from retro import export, pipeline

    video = export.probe(sequence_path)
    segmenter.points = search.body_points(face, video.height)
    job = pipeline.Job(name, frame, tuple(body))
    path = pipeline.run(
        job, video, segmenter, OUT / "tracks", source="automatic_face_match"
    )
    return video, path


def track_matches(checkpoint, limit=8, split="evaluation"):
    """Follow a sample of the evaluation matches and score them end to end."""
    from retro import predictions

    report = json.loads((OUT / "recognition.json").read_text())
    records = {r["sequence"]: r for r in development()}
    truth = {s: dataset.load_ground_truth(r) for s, r in records.items()}
    report_name = "end_to_end.json" if split == "evaluation" else f"end_to_end_{split}.json"
    segmenter = Segmenter(checkpoint)
    units, rows = [], []
    matched = [
        q
        for q in report["queries"]
        if q["outcome"] == "matched" and q["split"] == split
    ]
    # A seeded sample, so wrong and right matches are taken as they come.
    matched.sort(
        key=lambda q: hashlib.sha256(
            f"{SEED}:{q['character']}:{q['searched_video']}".encode()
        ).hexdigest()
    )
    sample = sorted(matched[:limit], key=lambda q: q["searched_video"])
    print(f"following {len(sample)} of {len(matched)} evaluation matches", flush=True)
    for q in sample:
        sequence = q["searched_video"]
        character = int(q["character"].split("_")[1])
        name = f"q_{q['character']}_in_{sequence}"
        started = time.time()
        path = OUT / "tracks" / f"{name}.jsonl"
        if not path.exists():  # a finished track is not repeated
            _, path = follow(
                segmenter,
                video_path(sequence),
                name,
                q["match_frame"],
                q["estimated_body_box"],
                q["face_box"],
            )
        head, items = predictions.read(path)
        frames = predictions.validate(
            head, items, expected={}, frame_count=len(items), height=H, width=W
        )
        wanted = character if q["character_present"] else -1
        unit = score_unit(truth[sequence], wanted, q["match_frame"], frames)
        k = q["match_frame"]
        mask = frames[k].runs or []
        true = truth[sequence][k].get(wanted, [])
        shared = masks.intersection(mask, true)
        union = masks.area(mask) + masks.area(true) - shared
        at_k = shared / union if union else 0.0
        overall = unit["segments"]["all"]["metrics"]["thresholds"]["0.5"]
        rows.append(
            {
                "query": name,
                "split": q["split"],
                "recognition": q["result"],
                "mask_iou_with_queried_character_at_match": round(at_k, 3),
                "end_to_end": overall,
                "seconds": round(time.time() - started),
                "predictions": path.name,
            }
        )
        units.append(unit)
        print(json.dumps(rows[-1]), flush=True)
        (OUT / report_name).write_text(
            json.dumps({"scope": SCOPE, "queries": rows}, indent=1)
        )
    result = {
        "scope": SCOPE,
        "matches_available": len(matched),
        "queries": rows,
        "evaluation_matches_aggregate": aggregate(units) if units else None,
    }
    (OUT / report_name).write_text(json.dumps(result, indent=1))


# Chosen on the calibration matches (scripts/tune_recheck.py), then frozen.
STRETCH_GATE = 0.30
ANCHOR_FLOOR = -1.0  # the stretch the tracker followed unbroken from the match is kept whole


def recheck(path, faces, reference, accept, match_frame, height, width):
    """Drop tracked frames whose face does not match the reference.

    Writes <name>.checked.jsonl next to the track and returns its path and the
    number of frames kept out of the frames that had a mask.
    """
    from retro import predictions
    from verify_tracks import evidence_for

    header, items = predictions.read(path)
    frames = predictions.validate(
        header, items, expected={}, frame_count=len(items), height=height, width=width
    )
    seen = evidence_for(frames, faces, reference, height)
    visible = [i for i, f in enumerate(frames) if f.runs]
    kept = search.verify(
        visible, seen, accept, match_frame, stretch_gate=STRETCH_GATE,
        anchor_floor=ANCHOR_FLOOR,
    )
    checked = [
        item
        if item["status"] != "visible_prediction" or i in kept
        else {
            "frame": item["frame"],
            "pts": item["pts"],
            "t_us": item["t_us"],
            "status": "uncertain",
        }
        for i, item in enumerate(items)
    ]
    out = path.with_name(path.name.replace(".jsonl", ".checked.jsonl"))
    predictions.write(out, header, checked)
    return out, len(kept), len(visible)


# Chosen on the calibration matches, then frozen.
COLOUR_BAR = 0.70


def colour_guard(path, video_file, match_frame, height, width):
    """Drop tracked frames whose clothing colours differ from the matched body."""
    from appearance import similarities, smooth
    from retro import predictions

    header, items = predictions.read(path)
    frames = predictions.validate(
        header, items, expected={}, frame_count=len(items), height=height, width=width
    )
    look = smooth(similarities(video_file, frames, match_frame, height, width), len(items))
    kept = {i for i, f in enumerate(frames) if f.runs and look.get(i, 1.0) >= COLOUR_BAR}
    checked = [
        item
        if item["status"] != "visible_prediction" or i in kept
        else {"frame": item["frame"], "pts": item["pts"], "t_us": item["t_us"], "status": "uncertain"}
        for i, item in enumerate(items)
    ]
    out = path.with_name(path.name.replace(".jsonl", ".colour.jsonl"))
    predictions.write(out, header, checked)
    return out, len(kept), sum(1 for f in frames if f.runs)


def query(portrait, video_file, checkpoint, out_name, result_file=None, mode="follow"):
    """The whole product path for one reference image."""
    import cv2

    from retro import export

    def finish(result):
        print(json.dumps(result, indent=1))
        if result_file:
            Path(result_file).write_text(json.dumps(result, indent=1))

    models = FaceModels()
    image = cv2.imread(str(portrait))
    if image is None:
        raise SystemExit("the reference image cannot be read")
    threshold = json.loads((OUT / "recognition.json").read_text())["accept_threshold"]
    print("stage: reading the portrait", flush=True)
    reference = models.portrait(image)
    print("stage: looking for faces in the video", flush=True)
    faces = [
        search.Face(r["frame"], tuple(r["box"]), r["score"], tuple(r["embedding"]))
        for r in index_video(video_file, models)
    ]
    decision = search.search(reference, faces, threshold)
    if decision.outcome != "matched":
        finish({"outcome": decision.outcome, "reason": decision.reason})
        return
    info = export.probe(video_file)
    body = search.body_box(decision.box, info.width, info.height)
    print("stage: following the person", flush=True)
    segmenter = Segmenter(checkpoint)
    from retro import predictions

    def visible_frames(track):
        return sum(
            i["status"] == "visible_prediction" for i in predictions.read(track)[1]
        )

    _, path = follow(
        segmenter, video_file, out_name, decision.frame, body, decision.box
    )
    best, best_count = path, visible_frames(path)
    # A bad starting frame can lose the person at once: try other frames where the
    # face matches well, far from the ones already used, and keep the longest track.
    tried = [decision.frame]
    ranked = sorted(
        (f for f in faces if search.similarity(reference, f.embedding) >= threshold),
        key=lambda f: -search.similarity(reference, f.embedding),
    )
    while best_count < 0.5 * len(info.times) and len(tried) < 4:
        pick = next(
            (f for f in ranked if all(abs(f.frame - t) >= 150 for t in tried)), None
        )
        if pick is None:
            break
        tried.append(pick.frame)
        print(f"stage: the first start lost the person, trying frame {pick.frame}", flush=True)
        _, other = follow(
            segmenter, video_file, f"{out_name}_a{len(tried)}", pick.frame,
            search.body_box(pick.box, info.width, info.height), pick.box,
        )
        count = visible_frames(other)
        if count > best_count:
            best, best_count = other, count
    path = best
    check = mode == "faces"
    if mode == "faces":
        print("stage: checking the face along the way", flush=True)
        path, kept, seen = recheck(
            path, faces, reference, threshold, decision.frame, info.height, info.width
        )
    elif mode == "clothes":
        print("stage: checking the clothing colours along the way", flush=True)
        path, kept, seen = colour_guard(
            path, video_file, decision.frame, info.height, info.width
        )
    else:
        # Once the body is identified it is followed from start to end.
        from retro import predictions

        _, items = predictions.read(path)
        seen = kept = sum(i["status"] == "visible_prediction" for i in items)
    print("stage: writing the video and clips", flush=True)
    folder = OUT / "export" / out_name
    export.export(video_file, path, folder)
    finish(
        {
            "outcome": "matched",
            "reason": decision.reason,
            "similarity": decision.similarity,
            "match_frame": decision.frame,
            "frames_followed": seen,
            "frames_kept_after_check": kept,
            "mode": mode,
            "folder": str(folder),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("index", "evaluate", "track", "query"))
    parser.add_argument("--checkpoint", default=str(ROOT / "data/local" /
                        "sam2.1_hiera_base_plus.pt"))
    parser.add_argument("--portrait")
    parser.add_argument("--video")
    parser.add_argument("--name", default="query")
    parser.add_argument("--result")
    parser.add_argument("--mode", default="follow", choices=("follow", "clothes", "faces"))
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--split", default="evaluation")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "index":
        models = FaceModels()
        for record in development():
            sequence = record["sequence"]
            started = time.time()
            found = index_video(video_path(sequence), models)
            (OUT / f"faces_{sequence}.json").write_text(json.dumps(found))
            print(f"{sequence}: {len(found)} faces in {time.time() - started:.0f} s")
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "track":
        track_matches(args.checkpoint, args.limit, args.split)
    else:
        query(args.portrait, args.video, args.checkpoint, args.name, args.result, args.mode)


if __name__ == "__main__":
    main()
