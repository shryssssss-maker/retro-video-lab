"""Make the repository root importable and build tiny videos with known timestamps."""

import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MS = Fraction(1, 1000)


@pytest.fixture
def make_video(tmp_path):
    """make_video(name, times_ms, ...) writes a clip whose frames have those PTS."""

    def make(name, times_ms, *, bframes=0, streams=1, faststart=False, form=None):
        path = tmp_path / name
        options = {"movflags": "faststart"} if faststart else {}
        with av.open(str(path), "w", format=form, options=options) as container:
            outputs = []
            for _ in range(streams):
                stream = container.add_stream(
                    "libx264",
                    rate=20,
                    options={"bf": str(bframes), "b-pyramid": "normal"},
                )
                stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
                stream.codec_context.time_base = MS
                outputs.append(stream)
            for index, time in enumerate(times_ms):
                for stream in outputs:
                    image = np.full((48, 64, 3), (index * 37) % 256, np.uint8)
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    frame.pts, frame.time_base = time, MS
                    for packet in stream.encode(frame):
                        container.mux(packet)
            for stream in outputs:
                for packet in stream.encode():
                    container.mux(packet)
        return path

    return make
