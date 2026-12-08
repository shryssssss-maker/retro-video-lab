"""Annotated video, one clip per appearance and a CSV (PyAV, NumPy, Pillow).

Frames are decoded, drawn and encoded one at a time. Outputs are re-encoded
H.264 without sound. Each starts at time 0 and keeps the source's frame spacing;
the CSV maps every clip back to source timestamps. A drawn mask is a model's
prediction for a hand-marked subject, not a recognition of anyone.
"""

import csv
from dataclasses import asdict
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from . import dataset, masks, media, pipeline

COLOUR = np.array([255, 0, 255], np.float32)
LABELS = {
    "visible_prediction": "predicted mask",
    "not_visible_prediction": "no mask predicted",
    "uncertain": "uncertain",
    "not_processed": "not processed",
}


def probe(path):
    """Decode the whole file once and return a pipeline.Video."""
    times, duration = [], 0
    width = height = None
    for time, frame in media.frames(path):
        if width is None:
            width, height = frame.width, frame.height
        elif (frame.width, frame.height) != (width, height):
            raise media.MediaError(f"picture size changes at frame {time.frame_index}")
        times.append(time)
        duration = frame.duration or 0
    if not duration:  # not stated: assume the last gap repeats
        duration = times[-1].pts - times[-2].pts if len(times) > 1 else 1
    return pipeline.Video(
        Path(path),
        width,
        height,
        tuple(times),
        times[-1].pts + duration,
        dataset.video_identity(path),
    )


def draw(image, record, reference_frame):
    """The RGB array with the predicted mask, if any, and a caption."""
    if record["status"] == "visible_prediction":
        height, width = image.shape[:2]
        flat = np.zeros(height * width, bool)
        for start, end in masks.decode(record["rle"], height, width):
            flat[start:end] = True
        mask = flat.reshape(width, height).T
        padded = np.pad(mask, 1)
        inner = (
            padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        painted = image.astype(np.float32)
        painted[mask] = 0.8 * painted[mask] + 0.2 * COLOUR
        painted[mask & ~inner] = COLOUR
        image = painted.astype(np.uint8)
    picture = Image.fromarray(image)
    marked = " (marked by hand here)" if record["frame"] == reference_frame else ""
    text = (
        f"hand-marked subject: {LABELS[record['status']]}{marked}\n"
        f"frame {record['frame']}  {record['t_us'] / 1e6:.3f} s"
    )
    pen = ImageDraw.Draw(picture)
    pen.multiline_text(
        (6, 4), text, fill="white", stroke_width=2, stroke_fill="black"
    )
    return np.asarray(picture)


class _Writer:
    """An H.264 MP4 whose frame times are given in the source's time base."""

    def __init__(self, path, video):
        self.time_base = video.time_base
        self.durations = {}
        self.container = av.open(str(path), "w", format="mp4")
        # No B-frames, so packets leave in presentation order with simple times.
        self.stream = self.container.add_stream("libx264", options={"bf": "0"})
        # yuv420p needs even sizes; an odd picture gains one repeated edge.
        self.pad = (video.height % 2, video.width % 2)
        self.stream.width = video.width + self.pad[1]
        self.stream.height = video.height + self.pad[0]
        self.stream.pix_fmt = "yuv420p"
        self.stream.codec_context.time_base = self.time_base

    def add(self, image, pts, duration):
        if any(self.pad):
            image = np.pad(image, ((0, self.pad[0]), (0, self.pad[1]), (0, 0)), "edge")
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
        frame.pts, frame.time_base = pts, self.time_base
        self.durations[pts] = duration
        self._mux(self.stream.encode(frame))

    def _mux(self, packets):
        for packet in packets:
            packet.duration = self.durations.pop(packet.pts, packet.duration)
            self.container.mux(packet)

    def close(self):
        self._mux(self.stream.encode())
        self.container.close()


def _write_csv(path, video, found):
    base = video.time_base
    with open(path, "w", newline="", encoding="utf-8") as file:
        table = csv.writer(file)
        table.writerow(
            [
                *pipeline.Appearance.__dataclass_fields__,
                "time_base",
                "start_s",
                "last_s",
                "clip",
            ]
        )
        for item in found:
            table.writerow(
                [
                    *asdict(item).values(),
                    f"{base.numerator}/{base.denominator}",
                    f"{item.start_us / 1e6:.6f}",
                    f"{item.last_us / 1e6:.6f}",
                    clip_name(item),
                ]
            )


def clip_name(appearance):
    return f"clip_{appearance.number:03d}.mp4"


def export(video_path, prediction_path, folder):
    """Write annotated.mp4, appearances.csv and the clips into folder.

    Files appear only if the whole export succeeds. Returns their paths.
    """
    video = probe(video_path)
    head, records = pipeline.load(prediction_path, video)
    k = head["reference_frame"]
    found = pipeline.appearances(records, k)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pts = [t.pts for t in video.times] + [video.end_pts]
    names = ["annotated.mp4", "appearances.csv", *map(clip_name, found)]
    parts = {name: folder / f"{name}.part" for name in names}

    open_writers = []
    try:
        whole = _Writer(parts["annotated.mp4"], video)
        open_writers.append(whole)
        pending, clip = iter(found), None
        current = next(pending, None)
        for time, frame in media.frames(video_path):
            index = time.frame_index
            image = draw(frame.to_ndarray(format="rgb24"), records[index], k)
            duration = pts[index + 1] - pts[index]
            whole.add(image, time.pts - pts[0], duration)
            if current is None or index < current.first_frame:
                continue
            if clip is None:
                clip = _Writer(parts[clip_name(current)], video)
                open_writers.append(clip)
            clip.add(image, time.pts - current.start_pts, duration)
            if index == current.last_frame:
                open_writers.remove(clip)
                clip.close()
                current, clip = next(pending, None), None
        open_writers.remove(whole)
        whole.close()
        _write_csv(parts["appearances.csv"], video, found)
    except BaseException:
        for writer in open_writers:
            writer.container.close()
        for part in parts.values():
            part.unlink(missing_ok=True)
        raise

    for name, part in parts.items():
        part.replace(folder / name)
    return {
        "annotated": folder / "annotated.mp4",
        "csv": folder / "appearances.csv",
        "clips": [folder / clip_name(item) for item in found],
        "appearances": found,
    }
