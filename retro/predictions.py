"""Prediction files (protocol: "Prediction files"). Standard library only.

Any tracker or future recognition stage writes this format; scoring reads only it.
"""

import json
from dataclasses import dataclass
from fractions import Fraction

from . import masks
from .timing import relative_us

FORMAT = "retro-predictions/1"
STATUSES = (
    "visible_prediction",
    "not_visible_prediction",
    "uncertain",
    "not_processed",
)
TARGET_SOURCES = (
    "manual_prompt",  # an operator (or a ground-truth box standing in) marked it
    "automatic_face_match",  # retro.search chose it from a reference portrait
)
HEADER_KEYS = {
    "format",
    "sequence",
    "mask_track_id",
    "reference_frame",
    "manifest_sha256",
    "video",
    "time_base",
    "target_source",
    "producer",
}
RECORD_KEYS = {"frame", "pts", "t_us", "status"}


class PredictionError(ValueError):
    """A prediction file the evaluator will not score."""


@dataclass(frozen=True)
class Frame:
    status: str
    runs: list | None  # foreground runs, only for visible_prediction
    t_us: int


def write(path, header, records):
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for item in (header, *records):
            file.write(json.dumps(item, separators=(",", ":")) + "\n")


def read(path):
    """Return (header, records) as parsed, without validating them."""
    try:
        with open(path, encoding="utf-8") as file:
            items = [json.loads(line) for line in file]
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PredictionError(f"not JSON Lines: {error}") from error
    if not items or not all(isinstance(item, dict) for item in items):
        raise PredictionError("expected a header object and frame objects")
    return items[0], items[1:]


def validate(header, records, *, expected, frame_count, height, width):
    """Check a parsed file and return one Frame per video frame.

    expected holds the header values the manifest fixes, for example sequence,
    mask_track_id, reference_frame, manifest_sha256 and video.
    """
    if set(header) != HEADER_KEYS:
        raise PredictionError("header fields differ from the format")
    if header["format"] != FORMAT:
        raise PredictionError(f"unknown format: {header['format']}")
    for key, value in expected.items():
        if header[key] != value:
            raise PredictionError(f"header {key} does not match the manifest")
    if header["target_source"] not in TARGET_SOURCES:
        raise PredictionError(f"unknown target_source: {header['target_source']}")
    producer = header["producer"]
    if not isinstance(producer, dict) or set(producer) != {"name", "revision"}:
        raise PredictionError("producer needs a name and a revision")
    base = header["time_base"]
    if not (
        isinstance(base, list)
        and len(base) == 2
        and all(type(v) is int and v > 0 for v in base)
    ):
        raise PredictionError("time_base must be two positive integers")
    time_base = Fraction(*base)
    if len(records) != frame_count:
        raise PredictionError(f"{len(records)} frame lines; need {frame_count}")

    out, previous, first = [], None, None
    for index, record in enumerate(records):
        where = f"frame line {index}"
        status = record.get("status")
        if status not in STATUSES:
            raise PredictionError(f"{where}: unknown status {status!r}")
        has_mask = status == "visible_prediction"
        if set(record) != RECORD_KEYS | ({"rle"} if has_mask else set()):
            raise PredictionError(f"{where}: fields do not fit status {status}")
        if type(record["frame"]) is not int or record["frame"] != index:
            raise PredictionError(f"{where}: frames must be 0 to N-1 in order")
        pts = record["pts"]
        if type(pts) is not int or (previous is not None and pts <= previous):
            raise PredictionError(f"{where}: timestamps must be increasing integers")
        first = pts if first is None else first
        previous = pts
        if record["t_us"] != relative_us(pts, first, time_base):
            raise PredictionError(f"{where}: t_us does not match pts")
        runs = None
        if has_mask:
            try:
                runs = masks.decode(record["rle"], height, width)
            except ValueError as error:
                raise PredictionError(f"{where}: {error}") from error
            if not runs:
                raise PredictionError(f"{where}: empty mask")
        out.append(Frame(status, runs, record["t_us"]))
    return out
