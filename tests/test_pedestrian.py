"""The pedestrian comparison on a tiny synthetic sequence, without a model."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "kaggle" / "general")]

import pedestrian  # noqa: E402
import worker  # noqa: E402

from retro import dataset, masks, predictions  # noqa: E402

FRAMES, HEIGHT, WIDTH, K = 8, 48, 64, 3
ARM = "sam2_bplus"


def square(x):
    out = np.zeros((HEIGHT, WIDTH), bool)
    out[4:20, x : x + 12] = True
    return out


def make_sequence(tmp_path, make_video, monkeypatch):
    for name, value in (("FRAMES", FRAMES), ("HEIGHT", HEIGHT), ("WIDTH", WIDTH)):
        monkeypatch.setattr(dataset, name, value)
    data = tmp_path / "motsynth"
    (data / "900" / "video").mkdir(parents=True)
    (data / "900" / "mots").mkdir()
    video = data / "900" / "video" / "900.mp4"
    make_video("clip.mp4", [50 * i for i in range(FRAMES)]).replace(video)
    gt = data / "900" / "mots" / "gt.txt"
    gt.write_text(
        "".join(
            f"{i + 1} 2001 2 {HEIGHT} {WIDTH} "
            f"{masks.encode(pedestrian.mask_to_runs(square(2 * i)), HEIGHT, WIDTH)}\n"
            for i in range(FRAMES)
        )
    )
    identity = dataset.video_identity(video)
    record = {
        "sequence": "900",
        "video": {"bytes": identity["bytes"], "zip_crc32": identity["crc32"]},
        "annotation_files": {
            "mots/gt.txt": {"sha256": hashlib.sha256(gt.read_bytes()).hexdigest()}
        },
        "targets": [{"mask_track_id": 2001, "reference_frame": K}],
    }
    manifest = tmp_path / "manifest.json"
    # The other splits name sequences that do not exist: touching one would fail.
    other = {**record, "sequence": "999"}
    manifest.write_text(
        json.dumps(
            {
                "splits": {
                    "development": [record],
                    "validation": [other],
                    "test": [other],
                }
            }
        )
    )
    return manifest, data


class Perfect:
    """The true square for each clip frame; the backward clip misbehaves."""

    uses_store = False

    def track(self, video, mask):
        backward = video.name.endswith("bwd")
        for index in range(len(video)):
            source = K - index if backward else K + index
            if backward and index == 2:
                yield index, np.zeros((HEIGHT, WIDTH), bool)  # says "not there"
            elif not (backward and index == 3):  # frame 0 is never produced
                yield index, square(2 * source)


def test_mask_runs_round_trip():
    mask = np.zeros((5, 7), bool)
    mask[:, 2] = mask[0, 3] = mask[4, 6] = True
    runs = pedestrian.mask_to_runs(mask)
    assert np.array_equal(pedestrian.runs_to_mask(runs, 5, 7), mask)
    assert masks.decode(masks.encode(runs, 5, 7), 5, 7) == runs
    assert pedestrian.mask_to_runs(np.zeros((5, 7))) == []


def test_prepare_track_merge_and_score(tmp_path, make_video, monkeypatch):
    manifest, data = make_sequence(tmp_path, make_video, monkeypatch)
    work, out = tmp_path / "work", tmp_path / "out"
    listing = pedestrian.prepare_clips(manifest, data, work)
    assert [(v["video"], v["frames"]) for v in listing] == [
        ("900_2001_fwd", FRAMES - K),
        ("900_2001_bwd", K + 1),
    ]
    layout = work / "data"
    decoded = work / "decoded" / "900"
    for name, sources in (("fwd", range(K, FRAMES)), ("bwd", range(K, -1, -1))):
        folder = layout / "frames" / f"900_2001_{name}"
        assert [p.read_bytes() for p in sorted(folder.glob("*.jpg"))] == [
            (decoded / f"{i:05d}.jpg").read_bytes() for i in sources
        ]
        prompt = Image.open(
            layout / "prompts" / f"900_2001_{name}" / "001" / "00000.png"
        )
        assert prompt.mode == "P"
        assert np.array_equal(np.array(prompt), square(2 * K).astype(np.uint8))

    job = {"arm": ARM, "data": str(layout), "out": str(out), "deadline": time.time() + 60}
    worker.run(job, adapter=Perfect())
    assert len(zipfile.ZipFile(out / "preds" / ARM / "900_2001_bwd__1.zip").namelist()) == 3

    summary = pedestrian.merge_and_score(None, manifest, data, work, out)
    header, records = predictions.read(out / "predictions" / ARM / "900_2001.jsonl")
    assert header["target_source"] == "manual_prompt"
    assert header["producer"]["name"] == ARM
    assert "bfloat16" in header["producer"]["revision"]
    assert [r["status"] for r in records] == [
        "not_processed",
        "not_visible_prediction",
        "visible_prediction",
        "visible_prediction",
        "visible_prediction",
        "visible_prediction",
        "visible_prediction",
        "visible_prediction",
    ]
    assert [r["t_us"] for r in records] == [50_000 * i for i in range(FRAMES)]
    row = summary["arms"][ARM]
    assert row["precision"] == 1 and row["wrong_subject"] == 0
    assert row["recall"] == 5 / 7  # the reference frame is not scored
    assert row["targets"]["900_2001"]["not_processed"] == 1
    assert json.loads((out / "summary.json").read_text()) == summary
    assert ARM in pedestrian.table(summary)
