"""Pass/fail annotation checks for one MOTSynth sequence (protocol rules).

Standard library only. Usage: python check_motsynth.py SEQUENCE_DIR
SEQUENCE_DIR holds mot/gt.txt, mot/seqinfo.ini and mots/gt.txt.
If video/<id>.mp4 is present its frame count and rate are checked too.
"""

import struct
import sys
from collections import defaultdict
from pathlib import Path

FRAMES, FPS, WIDTH, HEIGHT = 1800, 20, 1920, 1080
MISSING_MASK_LIMIT = 0.001
MASK_ID_BASE = 2000  # pedestrian class 2: mask id = 2000 + box id


def decode_counts(encoded):
    """Decode a COCO compressed RLE string into run lengths."""
    counts, i = [], 0
    while i < len(encoded):
        value, shift, more = 0, 0, True
        while more:
            c = ord(encoded[i]) - 48
            value |= (c & 0x1F) << shift
            more = bool(c & 0x20)
            i += 1
            shift += 5
            if not more and c & 0x10:
                value |= -1 << shift
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def intervals(counts):
    """Foreground [start, end) offsets in column-major order, and total length."""
    position, out = 0, []
    for index, run in enumerate(counts):
        if index % 2 and run:
            out.append((position, position + run))
        position += run
    return out, position


def area(runs):
    return sum(end - start for start, end in runs)


def bounding_box(runs, height=HEIGHT):
    """Tight [x, y, width, height] of a non-empty mask."""
    xs, ys = [], []
    for start, end in runs:
        first, last = start // height, (end - 1) // height
        xs += (first, last)
        if first == last:
            ys += (start % height, (end - 1) % height)
        else:
            ys += (0, height - 1)
    return [min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1]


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
    for line in (root / "mots" / "gt.txt").read_text().splitlines():
        frame, obj, _, height, width, rle = line.split(" ", 5)
        runs, length = intervals(decode_counts(rle))
        if (int(height), int(width)) != (HEIGHT, WIDTH) or length != HEIGHT * WIDTH:
            bad_sizes += 1
        repeated += int(obj) in masks[int(frame)]
        masks[int(frame)][int(obj)] = runs
    return info, boxes, masks, bad_sizes, repeated


def mp4_video_samples(path):
    """Return (sample count, set of sample durations, timescale) of the video track."""
    data = path.read_bytes()

    def boxes(start, end):
        while start + 8 <= end:
            size, kind = struct.unpack(">I4s", data[start : start + 8])
            header = 8
            if size == 1:
                size, header = struct.unpack(">Q", data[start + 8 : start + 16])[0], 16
            elif size == 0:
                size = end - start
            yield kind, start + header, start + size
            start += size

    def find(start, end, kind):
        return [(s, e) for k, s, e in boxes(start, end) if k == kind]

    (moov,) = find(0, len(data), b"moov")
    for trak in find(*moov, b"trak"):
        (mdia,) = find(*trak, b"mdia")
        (hdlr,) = find(*mdia, b"hdlr")
        if data[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
            continue
        (mdhd,) = find(*mdia, b"mdhd")
        offset = 20 if data[mdhd[0]] == 1 else 12
        timescale = struct.unpack(">I", data[mdhd[0] + offset : mdhd[0] + offset + 4])[0]
        (minf,) = find(*mdia, b"minf")
        (stbl,) = find(*minf, b"stbl")
        (stts,) = find(*stbl, b"stts")
        entries = struct.unpack(">I", data[stts[0] + 4 : stts[0] + 8])[0]
        table = [
            struct.unpack(">II", data[stts[0] + 8 + 8 * n : stts[0] + 16 + 8 * n])
            for n in range(entries)
        ]
        return sum(c for c, _ in table), {d for _, d in table}, timescale
    raise ValueError("no video track")


def frame_has_shared_pixel(masks):
    spans = sorted(span for runs in masks for span in runs)
    reach = 0
    for start, end in spans:
        if start < reach:
            return True
        reach = end
    return False


def check(root):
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
    video = list((root / "video").glob("*.mp4"))
    if video:
        count, durations, timescale = mp4_video_samples(video[0])
        if count != FRAMES or durations != {timescale // FPS}:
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
