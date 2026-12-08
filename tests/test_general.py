"""The general-object harness on tiny synthetic videos, without models or network."""

import json
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle" / "general"))

import prepare  # noqa: E402
import score  # noqa: E402
import worker  # noqa: E402


def palette_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array.astype(np.uint8))
    image.putpalette(prepare.PALETTE)
    image.save(path)


def square(x):
    array = np.zeros((24, 32), np.uint8)
    array[4:12, x : x + 8] = 1
    array[14:20, 20:28] = 2  # another object
    return array


def make_data(tmp_path, monkeypatch, frames=5):
    """An LVOS-style tree (frame numbers in steps of 5) and its manifest."""
    base = tmp_path / "lvos"
    for i in range(frames):
        stem = f"{1 + 5 * i:08d}"
        (base / "JPEGImages" / "v1").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), (i, i, i)).save(
            base / "JPEGImages" / "v1" / f"{stem}.jpg"
        )
        palette_png(base / "Annotations" / "v1" / f"{stem}.png", square(2 + i))
    manifest = tmp_path / "manifest.json"
    entry = {"video": "v1", "object": 1, "frames": frames}
    manifest.write_text(json.dumps({"development": {"lvos": [entry]}}))
    monkeypatch.setattr(prepare, "MANIFEST", manifest)
    data = tmp_path / "data"
    summary = prepare.prepare(data, sets=("lvos",), lvos=base)
    return data, summary


class Follows:
    """Returns the true square, except where told to jump to the other object."""

    uses_store = False

    def __init__(self, jump=()):
        self.jump = jump

    def track(self, video, mask):
        assert mask.dtype == bool and mask.sum() == 64
        for i in range(len(video)):
            yield i, square(2 + i) == (2 if i in self.jump else 1)


class Boxes:
    """Stand-in for SAM 2's evaluator: J is IoU, F is 1 or 0."""

    def __init__(self):
        self.objects_in_gt = set()
        self.object_iou, self.boundary_f = {1: []}, {1: []}

    def feed_frame(self, mask, gt):
        union = np.logical_or(mask, gt).sum()
        value = np.logical_and(mask, gt).sum() / union if union else 1.0
        self.object_iou[1].append(value)
        self.boundary_f[1].append(float(value == 1))


def job(tmp_path, data, **changes):
    return {
        "arm": "fake",
        "data": str(data),
        "out": str(tmp_path / "out"),
        "deadline": time.time() + 600,
        **changes,
    }


def test_prepare_renumbers_frames_and_gives_only_the_first_mask(tmp_path, monkeypatch):
    data, summary = make_data(tmp_path, monkeypatch)
    assert summary["object_frames"] == 5 and summary["objects"] == 1
    names = sorted(p.name for p in (data / "frames" / "v1").iterdir())
    assert names == [f"{i:05d}.jpg" for i in range(5)]
    prompts = list((data / "prompts" / "v1").rglob("*.png"))
    assert [p.parent.name + "/" + p.name for p in prompts] == ["001/00000.png"]
    assert np.array_equal(np.array(Image.open(prompts[0])), square(2) == 1)


def test_worker_saves_every_frame_and_scores_wrong_objects(tmp_path, monkeypatch):
    data, _ = make_data(tmp_path, monkeypatch)
    stats = worker.run(job(tmp_path, data), Follows(jump=(2,)))
    assert stats["objects"][0]["complete"]
    out = tmp_path / "out"
    with zipfile.ZipFile(out / "preds" / "fake" / "v1__1.zip") as saved:
        assert len(saved.namelist()) == 5
        assert np.array(Image.open(BytesIO(saved.read("00001.png")))).max() == 1
    assert score.score_all(data, out, Boxes) == 1
    row = json.loads((out / "scores" / "fake" / "v1__1.json").read_text())
    # frames 1 to 3 are scored; frame 2 was on the other object
    assert (row["scored_frames"], row["tp"], row["fp"], row["fn"]) == (3, 2, 1, 1)
    assert row["wrong_object"] == 1
    assert abs(row["j"] - 200 / 3) < 1e-6
    assert score.score_all(data, out, Boxes) == 0


def test_worker_stops_after_three_failures(tmp_path, monkeypatch):
    data, _ = make_data(tmp_path, monkeypatch)
    listing = json.loads((data / "videos.json").read_text())
    listing["videos"][0]["objects"] = [1, 1, 1, 1]
    (data / "videos.json").write_text(json.dumps(listing))

    class Breaks:
        uses_store = False

        def track(self, video, mask):
            raise RuntimeError("no")
            yield

    stats = worker.run(job(tmp_path, data), Breaks())
    assert len(stats["objects"]) == 3 and stats["aborted"]
    assert len(stats["not_run"]) == 1


def test_the_frame_store_works_without_pyav(tmp_path, monkeypatch):
    """Kaggle sessions of this harness do not install PyAV."""
    data, _ = make_data(tmp_path, monkeypatch)
    for name in list(sys.modules):
        if name in ("sam2_frames", "retro.media") or name.split(".")[0] == "av":
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "av", None)  # importing it now fails
    store = worker.Video(data / "frames" / "v1").store(32)
    assert len(store) == 5


def test_worker_does_not_start_after_the_deadline(tmp_path, monkeypatch):
    data, _ = make_data(tmp_path, monkeypatch)
    stats = worker.run(job(tmp_path, data, deadline=0), Follows())
    assert stats["not_run"][0]["reason"] == "time limit"
