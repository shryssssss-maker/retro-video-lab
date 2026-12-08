"""The prediction format: what is accepted, and every way a file is rejected."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from retro import dataset, masks, predictions

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from evaluate import score_files  # noqa: E402

H, W, N = 40, 40, 4
SQUARE = masks.encode([(c * H, c * H + 12) for c in range(12)], H, W)
EXPECTED = {"sequence": "001", "reference_frame": 1}


def header(**changes):
    values = {
        "format": predictions.FORMAT,
        "sequence": "001",
        "mask_track_id": 2001,
        "reference_frame": 1,
        "manifest_sha256": "0" * 64,
        "video": {"bytes": 1, "crc32": "00000000"},
        "time_base": [1, 1000],
        "target_source": "manual_prompt",
        "producer": {"name": "test", "revision": "1"},
    }
    return {**values, **changes}


def records():
    out = [
        {"frame": i, "pts": i * 50, "t_us": i * 50_000, "status": "uncertain"}
        for i in range(N)
    ]
    out[0].update(status="visible_prediction", rle=SQUARE)
    return out


def validate(head, rows):
    return predictions.validate(
        head, rows, expected=EXPECTED, frame_count=N, height=H, width=W
    )


def test_a_written_file_is_read_back_and_accepted(tmp_path):
    path = tmp_path / "p.jsonl"
    predictions.write(path, header(), records())
    frames = validate(*predictions.read(path))
    assert [f.status for f in frames][:2] == ["visible_prediction", "uncertain"]
    assert masks.area(frames[0].runs) == 144
    assert frames[3].t_us == 150_000


def duplicate_frame(rows):
    rows[2]["frame"] = 1


def missing_frame(rows):
    del rows[2]


def extra_frame(rows):
    rows.append({"frame": 4, "pts": 200, "t_us": 200_000, "status": "uncertain"})


def unknown_status(rows):
    rows[1]["status"] = "maybe"


def mask_without_visible_status(rows):
    rows[1]["rle"] = SQUARE


def visible_without_mask(rows):
    del rows[0]["rle"]


def empty_mask(rows):
    rows[0]["rle"] = masks.encode([], H, W)


def wrong_size_mask(rows):
    rows[0]["rle"] = masks.encode([(0, 5)], H, W + 1)


def time_goes_back(rows):
    rows[2].update(pts=50, t_us=50_000)


def wrong_microseconds(rows):
    rows[2]["t_us"] += 1


@pytest.mark.parametrize(
    "damage",
    [
        duplicate_frame,
        missing_frame,
        extra_frame,
        unknown_status,
        mask_without_visible_status,
        visible_without_mask,
        empty_mask,
        wrong_size_mask,
        time_goes_back,
        wrong_microseconds,
    ],
)
def test_damaged_records_are_rejected(damage):
    rows = records()
    damage(rows)
    with pytest.raises(predictions.PredictionError):
        validate(header(), rows)


@pytest.mark.parametrize(
    "changes",
    [
        {"format": "other"},
        {"sequence": "002"},
        {"reference_frame": 2},
        {"target_source": "face_recognition"},
        {"producer": {"name": "test"}},
        {"time_base": [1, 0]},
        {"extra": 1},
    ],
)
def test_wrong_headers_are_rejected(changes):
    with pytest.raises(predictions.PredictionError):
        validate(header(**changes), records())


def test_non_json_is_rejected(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text("not json\n")
    with pytest.raises(predictions.PredictionError):
        predictions.read(path)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A one-sequence manifest with matching ground truth, in a temporary folder."""
    monkeypatch.setattr(dataset, "FRAMES", N)
    monkeypatch.setattr(dataset, "HEIGHT", H)
    monkeypatch.setattr(dataset, "WIDTH", W)
    truth = "".join(f"{f} 2001 2 {H} {W} {SQUARE}\n" for f in range(1, N + 1))
    folder = tmp_path / "001" / "mots"
    folder.mkdir(parents=True)
    (folder / "gt.txt").write_bytes(truth.encode())
    manifest = {
        "splits": {
            "development": [
                {
                    "sequence": "001",
                    "video": {"bytes": 1, "zip_crc32": "00000000"},
                    "annotation_files": {
                        "mots/gt.txt": {
                            "sha256": hashlib.sha256(truth.encode()).hexdigest()
                        }
                    },
                    "targets": [{"mask_track_id": 2001, "reference_frame": 1}],
                }
            ]
        }
    }
    path = tmp_path / "manifest.json"
    path.write_bytes(json.dumps(manifest).encode())
    return tmp_path, path


def write_unit(folder, manifest_path):
    digest = dataset.load_manifest(manifest_path)[1]
    rows = [
        {
            "frame": i,
            "pts": i * 50,
            "t_us": i * 50_000,
            "status": "visible_prediction",
            "rle": SQUARE,
        }
        for i in range(N)
    ]
    path = folder / "unit.jsonl"
    predictions.write(path, header(manifest_sha256=digest), rows)
    return path


def test_scoring_files_end_to_end(project):
    folder, manifest = project
    path = write_unit(folder, manifest)
    report = score_files([path], "development", folder, manifest)
    assert (report["units_scored"], report["units_in_split"]) == (1, 1)
    metrics = report["aggregate"]["segments"]["all"]["micro"]["thresholds"]["0.5"]
    assert metrics["f1"] == 1.0
    assert report["units"][0]["target_source"] == "manual_prompt"


def test_changed_ground_truth_is_rejected(project):
    folder, manifest = project
    path = write_unit(folder, manifest)
    with open(folder / "001" / "mots" / "gt.txt", "ab") as file:
        file.write(b"\n")
    with pytest.raises(ValueError, match="differs from manifest"):
        score_files([path], "development", folder, manifest)


def test_other_manifest_and_repeated_units_are_rejected(project):
    folder, manifest = project
    path = write_unit(folder, manifest)
    with pytest.raises(predictions.PredictionError, match="twice"):
        score_files([path, path], "development", folder, manifest)
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(predictions.PredictionError, match="manifest_sha256"):
        score_files([path], "development", folder, manifest)
