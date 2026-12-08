"""Decoding and timestamps, on videos whose timestamps are chosen by the test."""

from fractions import Fraction

import av
import pytest

from retro import media, mp4_index
from retro.timing import Timeline, TimestampError, relative_us

CLIPS = {
    "constant_rate": ([i * 50 for i in range(12)], {}),
    "nonzero_start": ([500 + i * 50 for i in range(8)], {}),
    "variable_rate": ([0, 40, 130, 150, 400, 410, 500, 900], {}),
    "reordered_b_frames": ([i * 50 for i in range(16)], {"bframes": 3}),
}


@pytest.mark.parametrize("name", CLIPS)
def test_timestamps_equal_the_values_written(make_video, name):
    times_ms, options = CLIPS[name]
    path = make_video(f"{name}.mp4", times_ms, **options)
    times = [time for time, _ in media.frames(path)]
    assert [t.frame_index for t in times] == list(range(len(times_ms)))
    assert [t.pts * t.time_base for t in times] == [Fraction(v, 1000) for v in times_ms]
    assert [t.relative_time_us for t in times] == [
        (v - times_ms[0]) * 1000 for v in times_ms
    ]
    assert {t.timestamp_quality for t in times} == {"pts"}


@pytest.mark.parametrize("name", CLIPS)
def test_sample_tables_agree_without_ffmpeg(make_video, name):
    times_ms, options = CLIPS[name]
    path = make_video(f"{name}.mp4", times_ms, **options)
    assert mp4_index.presentation_times(path) == [Fraction(v, 1000) for v in times_ms]


def test_b_frame_clip_really_is_reordered(make_video):
    path = make_video("b.mp4", CLIPS["reordered_b_frames"][0], bframes=3)
    assert any(offset for _, offset in mp4_index.video_tables(path)["offsets"])


def test_frames_arrive_in_presentation_order_with_their_pictures(make_video):
    path = make_video("b.mp4", CLIPS["reordered_b_frames"][0], bframes=3)
    brightness = [
        frame.to_ndarray(format="rgb24").mean() for _, frame in media.frames(path)
    ]
    expected = [(index * 37) % 256 for index in range(len(brightness))]
    assert all(abs(got - want) < 8 for got, want in zip(brightness, expected))


def test_describe_reports_metadata(make_video):
    info = media.describe(make_video("c.mp4", [i * 50 for i in range(10)]))
    assert info["decoded_frames"] == info["listed_frames"] == 10
    assert (info["width"], info["height"]) == (64, 48)
    assert info["estimated_timestamps"] == 0
    assert info["last_relative_time_us"] == 450_000


def test_truncated_file_without_index_is_rejected(make_video):
    path = make_video("t.mp4", [i * 50 for i in range(20)])
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(media.MediaError):
        list(media.frames(path))


def test_truncated_data_with_index_is_rejected(make_video):
    path = make_video("f.mp4", [i * 50 for i in range(60)], faststart=True)
    data = path.read_bytes()
    start = data.index(b"mdat")
    path.write_bytes(data[: start + (len(data) - start) // 2])
    with pytest.raises(media.MediaError):
        list(media.frames(path))


def test_rotated_video_is_rejected(make_video):
    path = make_video("r.mp4", [0, 50, 100])
    data = bytearray(path.read_bytes())
    box = data.index(b"tkhd")
    matrix = box + 4 + (52 if data[box + 4] == 1 else 40)
    quarter_turn = (0, 0x10000, 0, -0x10000, 0, 0, 48 << 16, 0, 0x40000000)
    data[matrix : matrix + 36] = b"".join(
        (value & 0xFFFFFFFF).to_bytes(4, "big") for value in quarter_turn
    )
    path.write_bytes(data)
    with pytest.raises(media.MediaError, match="rotated"):
        list(media.frames(path))


def test_two_video_streams_are_rejected(make_video):
    path = make_video("two.mp4", [0, 50, 100], streams=2)
    with pytest.raises(media.MediaError, match="2 video streams"):
        list(media.frames(path))


def test_other_containers_are_rejected(make_video):
    path = make_video("clip.mkv", [0, 50, 100], form="matroska")
    with pytest.raises(media.MediaError, match="not an MP4"):
        list(media.frames(path))


def test_not_a_video_is_rejected(tmp_path):
    path = tmp_path / "x.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(media.MediaError):
        list(media.frames(path))


def test_missing_pts_is_estimated_and_marked():
    timeline = Timeline(Fraction(1, 1000), 20)
    records = [timeline.add(pts) for pts in (100, None, 200)]
    assert [r.pts for r in records] == [100, 150, 200]
    assert [r.timestamp_quality for r in records] == ["pts", "estimated", "pts"]


@pytest.mark.parametrize(
    "rate, values",
    [(20, [None]), (None, [0, None]), (20, [0, 0]), (20, [50, 0]), (20, [0, None, 40])],
)
def test_untrustworthy_timestamps_raise(rate, values):
    timeline = Timeline(Fraction(1, 1000), rate)
    with pytest.raises(TimestampError):
        for pts in values:
            timeline.add(pts)


def test_microseconds_round_to_nearest():
    assert relative_us(1, 0, Fraction(1, 3)) == 333_333
    assert relative_us(2, 0, Fraction(1, 3)) == 666_667
    assert relative_us(90090, 0, Fraction(1, 90000)) == 1_001_000
