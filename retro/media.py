"""Streaming video decoding with source timestamps (PyAV).

Accepted input: an MP4 with exactly one video stream and no rotation. Anything
else raises MediaError rather than being converted silently.
"""

from contextlib import contextmanager

import av

from .timing import Timeline, TimestampError


class MediaError(Exception):
    """Unsupported, damaged or inconsistent video."""


@contextmanager
def open_video(path):
    """Yield (container, video stream) for an accepted file."""
    try:
        container = av.open(str(path))
    except (av.error.FFmpegError, OSError) as error:
        raise MediaError(f"cannot open video: {type(error).__name__}") from error
    with container:
        if "mp4" not in container.format.name.split(","):
            raise MediaError(f"not an MP4 file: {container.format.name}")
        if len(container.streams.video) != 1:
            raise MediaError(f"{len(container.streams.video)} video streams; need 1")
        yield container, container.streams.video[0]


def frames(path):
    """Yield (FrameTime, av.VideoFrame) one at a time, in presentation order.

    Damage can only be detected as decoding proceeds, so a result is complete
    only if the iterator finishes without raising.
    """
    with open_video(path) as (container, stream):
        timeline = Timeline(stream.time_base, stream.average_rate)
        try:
            for frame in container.decode(stream):
                if frame.rotation:
                    raise MediaError(f"rotated video ({frame.rotation} degrees)")
                if frame.is_corrupt:
                    raise MediaError(f"corrupt frame {timeline.count}")
                yield timeline.add(frame.pts), frame
        except (av.error.FFmpegError, TimestampError) as error:
            raise MediaError(
                f"decoding failed after {timeline.count} frames: {error}"
            ) from error
        if stream.frames and timeline.count != stream.frames:
            raise MediaError(
                f"decoded {timeline.count} frames, container lists {stream.frames}"
            )
        if not timeline.count:
            raise MediaError("no frames decoded")


def describe(path):
    """Decode the whole file and return its metadata."""
    with open_video(path) as (container, stream):
        info = {
            "container": container.format.name,
            "codec": stream.codec_context.name,
            "width": stream.codec_context.width,
            "height": stream.codec_context.height,
            "time_base": [stream.time_base.numerator, stream.time_base.denominator],
            "average_rate": str(stream.average_rate),
            "listed_frames": stream.frames,
        }
    first = last = None
    count = estimated = 0
    for time, _ in frames(path):
        first = first or time
        last = time
        count += 1
        estimated += time.timestamp_quality == "estimated"
    info.update(
        decoded_frames=count,
        estimated_timestamps=estimated,
        first_pts=first.pts,
        last_pts=last.pts,
        last_relative_time_us=last.relative_time_us,
    )
    return info
