"""Append-only record of tracker output. Standard library only.

A tracker writes one line per finished frame, so an interrupted run keeps what
it has done. Frames with no line become "not_processed" in the prediction file.
"""

import json
from pathlib import Path

from . import masks


def entry(frame, runs, height, width):
    """The record for one frame; an empty mask means "not visible"."""
    if not runs:
        return {"frame": frame, "status": "not_visible_prediction"}
    return {
        "frame": frame,
        "status": "visible_prediction",
        "rle": masks.encode(runs, height, width),
    }


def read(path):
    """{frame: entry}. A line cut off by an interruption is dropped."""
    found = {}
    path = Path(path)
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if not line.endswith("\n"):
            break
        item = json.loads(line)
        found[item["frame"]] = item
    return found


def records(times, entries):
    """Prediction records for every frame, from FrameTime records and entries."""
    out = []
    for time in times:
        found = entries.get(time.frame_index)
        record = {
            "frame": time.frame_index,
            "pts": time.pts,
            "t_us": time.relative_time_us,
            "status": found["status"] if found else "not_processed",
        }
        if found and "rle" in found:
            record["rle"] = found["rle"]
        out.append(record)
    return out
