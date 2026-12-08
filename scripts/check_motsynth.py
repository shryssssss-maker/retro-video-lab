"""Pass/fail annotation checks for one MOTSynth sequence (protocol rules).

Standard library only. Usage: python check_motsynth.py SEQUENCE_DIR
SEQUENCE_DIR holds mot/gt.txt, mot/seqinfo.ini and mots/gt.txt.
If video/<id>.mp4 is present its frame count and rate are checked too.
"""

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retro.dataset import FRAMES, HEIGHT, WIDTH, read_mots_rows  # noqa: E402
from retro.mp4_index import video_tables  # noqa: E402

FPS = 20
MISSING_MASK_LIMIT = 0.001
MASK_ID_BASE = 2000  # pedestrian class 2: mask id = 2000 + box id


def read_seqinfo(text):
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def load(root):
    """Return (seqinfo, boxes{(frame, id): visibility}, masks{frame: {id: runs}},
    bad_sizes, repeated mask ids)."""
    info = read_seqinfo((root / "mot" / "seqinfo.ini").read_text())
    boxes = {}
    for line in (root / "mot" / "gt.txt").read_text().splitlines():
        f = line.split(",")
        boxes[int(f[0]), int(f[1])] = float(f[8])
    masks, bad_sizes, repeated = defaultdict(dict), 0, 0
    for frame, mask_id, height, width, runs, length, _ in read_mots_rows(
        root / "mots" / "gt.txt"
    ):
        if (height, width) != (HEIGHT, WIDTH) or length != HEIGHT * WIDTH:
            bad_sizes += 1
        repeated += mask_id in masks[frame]
        masks[frame][mask_id] = runs
    return info, boxes, masks, bad_sizes, repeated


def video_ok(path):
    """The MP4 sample table lists FRAMES samples, each 1/FPS seconds long."""
    try:
        tables = video_tables(path)
    except ValueError:  # truncated or unsupported file
        return False
    count = sum(c for c, _ in tables["durations"])
    durations = {d for _, d in tables["durations"]}
    return count == FRAMES and durations == {tables["timescale"] // FPS}


def frame_has_shared_pixel(masks):
    spans = sorted(span for runs in masks for span in runs)
    reach = 0
    for start, end in spans:
        if start < reach:
            return True
        reach = end
    return False


def check(root, with_video=True):
    """Return (list of failed rules, statistics, loaded data)."""
    info, boxes, masks, bad_sizes, repeated = load(root)
    failures = []
    wanted = {"seqLength": FRAMES, "frameRate": FPS, "imWidth": WIDTH, "imHeight": HEIGHT}
    if any(int(info.get(key, -1)) != value for key, value in wanted.items()):
        failures.append("format")
    frames = [f for f, _ in boxes] + list(masks)
    if not frames or min(frames) < 1 or max(frames) > FRAMES:
        failures.append("frame_range")
    if bad_sizes:
        failures.append("mask_size")
    mask_keys = {(f, obj - MASK_ID_BASE) for f, objs in masks.items() for obj in objs}
    unlinked = len(mask_keys - boxes.keys())
    if unlinked or repeated:
        failures.append("id_link")
    shared = sum(frame_has_shared_pixel(objs.values()) for objs in masks.values())
    if shared:
        failures.append("visible_only")
    visible_boxes = [key for key, visibility in boxes.items() if visibility > 0]
    missing = sum(key not in mask_keys for key in visible_boxes)
    if missing > MISSING_MASK_LIMIT * len(visible_boxes):
        failures.append("missing_masks")
    video = list((root / "video").glob("*.mp4")) if with_video else []
    if video and not video_ok(video[0]):
        failures.append("video")
    stats = {
        "box_rows": len(boxes),
        "mask_rows": sum(map(len, masks.values())),
        "unlinked_masks": unlinked,
        "repeated_mask_ids": repeated,
        "frames_with_shared_pixels": shared,
        "visible_boxes": len(visible_boxes),
        "visible_boxes_without_mask": missing,
    }
    return failures, stats, (info, boxes, masks)


def main():
    failures, stats, _ = check(Path(sys.argv[1]))
    for key, value in stats.items():
        print(f"{key}={value}")
    print("PASS" if not failures else f"FAIL: {', '.join(failures)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
