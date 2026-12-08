"""Jobs, the tracker interface and the exports, on tiny synthetic videos."""

import csv
from fractions import Fraction

import pytest

from retro import export, media, pipeline, predictions

# Variable frame spacing and a start that is not zero.
TIMES_MS = [500, 540, 630, 650, 900, 910, 1000, 1400]
VISIBLE = {1, 2, 5, 6, 7}


class Square:
    """A stand-in model: a fixed square on chosen frames, backward after forward."""

    name, revision = "square", "1"

    def __init__(self, frames=range(8)):
        self.frames = frames

    def track(self, job, video):
        runs = [(x * video.height + 20, x * video.height + 30) for x in range(10, 20)]
        for index in self.frames:
            yield index, runs if index in VISIBLE else []


@pytest.fixture
def video(make_video):
    return export.probe(make_video("source.mp4", TIMES_MS))


JOB = pipeline.Job("job-1", reference_frame=5, box=(10, 20, 10, 10))


def seconds(path):
    return [time.pts * time.time_base for time, _ in media.frames(path)]


def test_probe_reports_the_source(video):
    assert (video.width, video.height, len(video.times)) == (64, 48, 8)
    assert [t.pts * t.time_base for t in video.times] == [
        Fraction(v, 1000) for v in TIMES_MS
    ]
    assert video.end_pts > video.times[-1].pts


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"box": [60, 0, 10, 10]}, "outside the 64x48 picture"),
        ({"box": [-1, 0, 10, 10]}, "outside"),
        ({"box": [0, 40, 10, 9]}, "outside"),
        ({"box": [0, 0, 0, 10]}, "no area"),
        ({"box": [0, 0, 10.5, 10]}, "four whole numbers"),
        ({"reference_frame": 8}, r"out of range.*0 to 7"),
        ({"reference_frame": -1}, "out of range"),
        ({"job_id": "../x"}, "job_id"),
        ({"target_id": 0}, "target_id"),
    ],
)
def test_bad_jobs_are_refused_with_a_reason(video, changes, message):
    job = pipeline.Job.from_dict({**JOB.to_dict(), **changes})
    with pytest.raises(pipeline.JobError, match=message):
        pipeline.validate_job(job, video)


def test_job_description_round_trip():
    assert pipeline.Job.from_dict(JOB.to_dict()) == JOB
    with pytest.raises(pipeline.JobError, match="bad job description"):
        pipeline.Job.from_dict({**JOB.to_dict(), "portrait": "face.jpg"})


def test_run_writes_the_existing_prediction_format(video, tmp_path):
    path = pipeline.run(JOB, video, Square([5, 6, 7, 4, 3, 2, 1]), tmp_path / "out")
    head, records = pipeline.load(path, video)
    assert head["format"] == predictions.FORMAT
    assert head["target_source"] == "manual_prompt"
    assert head["producer"] == {"name": "square", "revision": "1"}
    assert records[0]["status"] == "not_processed"
    assert records[3]["status"] == "not_visible_prediction"
    assert [r["pts"] for r in records] == [t.pts for t in video.times]

    found = pipeline.appearances(records, JOB.reference_frame)
    assert [(a.first_frame, a.last_frame, a.relative_to_mark) for a in found] == [
        (1, 2, "before"),
        (5, 7, "contains"),
    ]
    assert found[0].start_pts == video.times[1].pts
    assert (found[1].start_us, found[1].last_us) == (410_000, 900_000)


@pytest.mark.parametrize("frames", [[8], [-1], [2, 2]])
def test_impossible_tracker_output_is_refused(video, tmp_path, frames):
    with pytest.raises(pipeline.JobError):
        pipeline.run(JOB, video, Square(frames), tmp_path / "out")


def test_interrupted_tracking_can_still_be_finished(video, tmp_path):
    class Broken(Square):
        def track(self, job, video):
            yield from Square([5, 6]).track(job, video)
            raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        pipeline.run(JOB, video, Broken(), tmp_path)
    path = pipeline.finish(
        JOB,
        video,
        tmp_path / "job-1.journal.jsonl",
        {"name": "square", "revision": "1"},
        tmp_path / "partial.jsonl",
    )
    statuses = [r["status"] for r in pipeline.load(path, video)[1]]
    assert statuses.count("not_processed") == 6


def test_export_keeps_source_timing(video, tmp_path):
    path = pipeline.run(JOB, video, Square(), tmp_path)
    made = export.export(video.path, path, tmp_path / "export")
    start = Fraction(TIMES_MS[0], 1000)
    source = [Fraction(v, 1000) for v in TIMES_MS]
    assert seconds(made["annotated"]) == [t - start for t in source]
    assert [p.name for p in made["clips"]] == ["clip_001.mp4", "clip_002.mp4"]
    for clip, (first, last) in zip(made["clips"], [(1, 2), (5, 7)]):
        assert seconds(clip) == [t - source[first] for t in source[first : last + 1]]
    with open(made["csv"], newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [r["start_pts"] for r in rows] == [
        str(video.times[1].pts),
        str(video.times[5].pts),
    ]
    assert [r["start_s"] for r in rows] == ["0.040000", "0.410000"]
    assert [r["clip"] for r in rows] == ["clip_001.mp4", "clip_002.mp4"]
    assert not list((tmp_path / "export").glob("*.part"))
    _, frame = next(iter(media.frames(made["annotated"])))
    assert (frame.width, frame.height) == (64, 48)


def test_export_with_no_appearance_has_no_clips(video, tmp_path):
    path = pipeline.run(JOB, video, Square([0, 3]), tmp_path)
    made = export.export(video.path, path, tmp_path / "export")
    assert made["clips"] == [] and made["appearances"] == []
    assert len(made["csv"].read_text(encoding="utf-8").splitlines()) == 1


def test_predictions_for_another_video_are_refused(video, make_video, tmp_path):
    path = pipeline.run(JOB, video, Square(), tmp_path)
    other = make_video("other.mp4", [t + 1 for t in TIMES_MS[:-1]] + [1500])
    with pytest.raises(predictions.PredictionError):
        export.export(other, path, tmp_path / "export")
    assert not (tmp_path / "export").exists()
