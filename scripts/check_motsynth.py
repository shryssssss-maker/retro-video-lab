"""Check that one MOTSynth sequence's video, boxes and masks agree.

Standard library only. Usage: python -I check_motsynth.py SEQUENCE_DIR
SEQUENCE_DIR holds video/<id>.mp4, mot/gt.txt and mots/gt.txt.
"""

import struct
import sys
from collections import defaultdict
from pathlib import Path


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
    """Foreground [start, end) offsets in column-major order."""
    position, out = 0, []
    for index, run in enumerate(counts):
        if index % 2 and run:
            out.append((position, position + run))
        position += run
    return out, position


def bounding_box(runs, height):
    xs, ys = [], []
    for start, end in runs:
        first, last = start // height, (end - 1) // height
        xs += (first, last)
        if first == last:
            ys += (start % height, (end - 1) % height)
        else:
            ys += (0, height - 1)
    return min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1


def box_iou(a, b):
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(width, 0) * max(height, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def overlap(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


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


def main():
    root = Path(sys.argv[1])
    (video,) = (root / "video").glob("*.mp4")
    count, durations, timescale = mp4_video_samples(video)
    print(f"video: samples={count} durations={durations} timescale={timescale}")

    boxes = {}
    for line in (root / "mot" / "gt.txt").read_text().splitlines():
        f = line.split(",")
        boxes[int(f[0]), int(f[1])] = (tuple(map(float, f[2:6])), float(f[8]))
    masks = defaultdict(dict)
    classes = set()
    for line in (root / "mots" / "gt.txt").read_text().splitlines():
        frame, obj, cls, height, width, rle = line.split(" ", 5)
        runs, length = intervals(decode_counts(rle))
        assert length == int(height) * int(width), "RLE length differs from image size"
        classes.add(int(cls))
        masks[int(frame)][int(obj)] = (runs, int(height))

    for name, keys in (
        ("boxes", list(boxes)),
        ("masks", [(f, o) for f, objs in masks.items() for o in objs]),
    ):
        frames = [f for f, _ in keys]
        ids = {o for _, o in keys}
        print(
            f"{name}: rows={len(keys)} frames={min(frames)}..{max(frames)} "
            f"tracks={len(ids)} ids={min(ids)}..{max(ids)}"
        )
    print(f"mask classes: {classes}")

    matched = unmatched = 0
    ious = []
    by_visibility = defaultdict(list)
    for frame, objs in masks.items():
        for obj, (runs, height) in objs.items():
            key = (frame, obj % 1000)
            if key not in boxes or not runs:
                unmatched += 1
                continue
            matched += 1
            box, visibility = boxes[key]
            ious.append(box_iou(bounding_box(runs, height), box))
            area = sum(e - s for s, e in runs)
            band = "low" if visibility < 0.34 else "mid" if visibility < 0.67 else "high"
            by_visibility[band].append(area / (box[2] * box[3]))
    ious.sort()
    print(f"id mapping mots_id % 1000: matched={matched} unmatched={unmatched}")
    print(
        f"mask-box vs MOT box IoU: median={ious[len(ious) // 2]:.3f} "
        f"p10={ious[len(ious) // 10]:.3f}"
    )
    for band in ("low", "mid", "high"):
        values = by_visibility[band]
        if values:
            print(
                f"visibility {band}: n={len(values)} "
                f"mean mask area / box area={sum(values) / len(values):.3f}"
            )

    pairs = overlapping = 0
    for frame in sorted(masks)[::50]:
        items = [runs for runs, _ in masks[frame].values()]
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                pairs += 1
                overlapping += overlap(a, b) > 0
    print(f"mask pairs sharing pixels (every 50th frame): {overlapping}/{pairs}")


if __name__ == "__main__":
    main()
