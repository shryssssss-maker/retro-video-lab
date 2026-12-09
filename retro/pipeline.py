"""One tracking job for one hand-marked subject. Standard library only.

An application describes the work as a Job, a Tracker (whichever model it wraps)
reports masks, and the result is an ordinary retro-predictions/1 file. Nothing
here searches for or recognises anyone: the subject is the one marked by hand.
"""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Protocol

from . import journal, predictions

JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")  # it becomes part of file names


class JobError(ValueError):
    """A job or a tracker result that cannot be used; the message says why."""


@dataclass(frozen=True)
class Job:
    """What the user asked for: a box around one subject in one frame."""

    job_id: str
    reference_frame: int  # 0-based decoded frame
    box: tuple  # (x, y, width, height) in pixels of the source picture
    target_id: int = 1

    @classmethod
    def from_dict(cls, data):
        try:
            job = cls(**data)
            return cls(job.job_id, job.reference_frame, tuple(job.box), job.target_id)
        except TypeError as error:
            raise JobError(f"bad job description: {error}") from error

    def to_dict(self):
        return {**asdict(self), "box": list(self.box)}


@dataclass(frozen=True)
class Video:
    """A decoded and accepted source video (see retro.export.probe)."""

    path: Path
    width: int
    height: int
    times: tuple  # one FrameTime per frame
    end_pts: int  # when the last frame stops being shown
    identity: dict  # {"bytes": ..., "crc32": ...}

    @property
    def time_base(self) -> Fraction:
        return self.times[0].time_base


class Tracker(Protocol):
    """The only thing a segmentation model has to provide.

    track() follows the marked subject both ways from job.reference_frame and
    yields (frame index, foreground runs as in retro.masks) at most once per
    frame, in any order. Empty runs mean "not visible". Frames never yielded
    are recorded as "not_processed".
    """

    name: str
    revision: str

    def track(self, job: Job, video: Video) -> Iterable[tuple[int, list]]: ...


def validate_job(job, video):
    """Raise JobError unless the job makes sense for this video."""
    if not isinstance(job.job_id, str) or not JOB_ID.fullmatch(job.job_id):
        raise JobError("job_id must be 1 to 64 letters, digits, '-' or '_'")
    if type(job.target_id) is not int or job.target_id < 1:
        raise JobError("target_id must be a positive whole number")
    last = len(video.times) - 1
    k = job.reference_frame
    if type(k) is not int or not 0 <= k <= last:
        raise JobError(
            f"reference_frame {k!r} is out of range; "
            f"the video has {last + 1} frames (0 to {last})"
        )
    box = job.box
    if len(box) != 4 or any(type(value) is not int for value in box):
        raise JobError("box must be four whole numbers: x, y, width, height")
    x, y, width, height = box
    if width < 1 or height < 1:
        raise JobError(f"box {list(box)} has no area")
    if x < 0 or y < 0 or x + width > video.width or y + height > video.height:
        raise JobError(
            f"box {list(box)} is outside the {video.width}x{video.height} picture"
        )


def header(job, video, producer, source="manual_prompt"):
    """The prediction header. With no frozen manifest, manifest_sha256 is the
    hash of the job description and its video, so such a file can never pass for
    a result on the evaluation manifest."""
    described = json.dumps(
        {"job": job.to_dict(), "video": video.identity},
        sort_keys=True,
        separators=(",", ":"),
    )
    base = video.time_base
    return {
        "format": predictions.FORMAT,
        "sequence": job.job_id,
        "mask_track_id": job.target_id,
        "reference_frame": job.reference_frame,
        "manifest_sha256": hashlib.sha256(described.encode()).hexdigest(),
        "video": video.identity,
        "time_base": [base.numerator, base.denominator],
        "target_source": source,
        "producer": producer,
    }


def _check_frame(index, video):
    if type(index) is not int or not 0 <= index < len(video.times):
        raise JobError(f"the tracker reported frame {index!r}, not in the video")


def finish(job, video, journal_path, producer, path, source="manual_prompt"):
    """Turn a journal (from here or from a remote machine) into a prediction file."""
    validate_job(job, video)
    if set(producer) != {"name", "revision"} or not all(
        isinstance(value, str) and value for value in producer.values()
    ):
        raise JobError("producer needs a name and a revision")
    if not Path(journal_path).is_file():
        raise JobError(f"no journal at {Path(journal_path).name}")
    entries = journal.read(journal_path)
    for index in entries:
        _check_frame(index, video)
    head = header(job, video, producer, source)
    records = journal.records(video.times, entries)
    _validate(head, records, video)
    predictions.write(path, head, records)
    return Path(path)


def run(job, video, tracker, folder, source="manual_prompt"):
    """Track, journalling each frame as it arrives, then write the predictions.

    If the tracker fails, the journal stays; finish() can still be called on it.
    """
    validate_job(job, video)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    journal_path = folder / f"{job.job_id}.journal.jsonl"
    done = set()
    with open(journal_path, "w", encoding="utf-8", newline="\n") as file:
        for index, runs in tracker.track(job, video):
            _check_frame(index, video)
            if index in done:
                raise JobError(f"the tracker reported frame {index} twice")
            done.add(index)
            item = journal.entry(index, runs, video.height, video.width)
            file.write(json.dumps(item, separators=(",", ":")) + "\n")
            file.flush()
    producer = {"name": tracker.name, "revision": tracker.revision}
    path = folder / f"{job.job_id}.jsonl"
    return finish(job, video, journal_path, producer, path, source)


def _validate(head, records, video):
    base = video.time_base
    return predictions.validate(
        head,
        records,
        expected={
            "video": video.identity,
            "time_base": [base.numerator, base.denominator],
        },
        frame_count=len(video.times),
        height=video.height,
        width=video.width,
    )


def load(path, video):
    """(header, records) of a prediction file that belongs to exactly this video."""
    head, records = predictions.read(path)
    _validate(head, records, video)
    k = head["reference_frame"]
    if type(k) is not int or not 0 <= k < len(video.times):
        raise predictions.PredictionError("reference_frame is not in the video")
    if [r["pts"] for r in records] != [t.pts for t in video.times]:
        raise predictions.PredictionError("timestamps differ from the video's")
    return head, records


@dataclass(frozen=True)
class Appearance:
    """An unbroken stretch of frames with a predicted mask (right or wrong)."""

    number: int  # from 1
    first_frame: int
    last_frame: int
    start_pts: int  # source timestamp of the first frame
    last_pts: int  # source timestamp of the last frame
    start_us: int  # microseconds after the first frame of the video
    last_us: int
    relative_to_mark: str  # "before", "contains" or "after"


def appearances(records, reference_frame):
    stretches = []
    for item in records:
        if item["status"] != "visible_prediction":
            continue
        if stretches and item["frame"] == stretches[-1][1]["frame"] + 1:
            stretches[-1][1] = item
        else:
            stretches.append([item, item])
    out = []
    for number, (first, last) in enumerate(stretches, 1):
        if last["frame"] < reference_frame:
            side = "before"
        elif first["frame"] > reference_frame:
            side = "after"
        else:
            side = "contains"
        out.append(
            Appearance(
                number,
                first["frame"],
                last["frame"],
                first["pts"],
                last["pts"],
                first["t_us"],
                last["t_us"],
                side,
            )
        )
    return out
