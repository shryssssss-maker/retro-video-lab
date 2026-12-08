"""scripts/face_verify.py with made-up images and stand-in models. No OpenCV."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import face_verify as fv  # noqa: E402

SETTINGS = {
    "identities": 40,
    "images_per_identity": 4,
    "calibration_identities": 20,
    "genuine_per_identity": 4,
    "impostors": 1400,
    "resamples": 20,
    "seed": 7,
}
BLIND = 255  # blue value of an image in which the stand-in detector finds nothing


def make_data(root, blind=()):
    """Flat colour PNGs: red codes the identity, green the image, blue "no face"."""
    for i in range(SETTINGS["identities"]):
        folder = root / f"{i:03d}"
        folder.mkdir(parents=True)
        for j in range(SETTINGS["images_per_identity"]):
            blue = BLIND if (i, j) in blind else 0
            Image.new("RGB", (16, 16), (6 * i + 5, 40 * j + 20, blue)).save(
                folder / f"{j}.png"
            )
    return root


def face_row(nose_x=5.0):
    return [0, 0, 10, 10, 2, 3, 8, 3, nose_x, 5, 3, 8, 7, 8, 0.99]


def detector(image):
    centre = image[image.shape[0] // 2, image.shape[1] // 2]  # BGR
    if centre[0] == BLIND:
        return None
    return face_row(5.0 + (int(centre[1]) // 40) * 0.5)


def aligner(image, face):
    centre = image[image.shape[0] // 2, image.shape[1] // 2]
    return np.full((fv.CROP, fv.CROP, 3), centre, np.uint8)


def embedder(crop):
    identity, noise = int(crop[0, 0, 2]), int(crop[0, 0, 1])
    base = np.random.default_rng(identity).normal(size=32)
    return base + 0.1 * np.random.default_rng(1000 + noise).normal(size=32)


def run(data, out, detect=detector):
    return fv.run_study(
        data,
        detect,
        aligner,
        {"one": embedder, "two": embedder},
        out,
        settings=SETTINGS,
        pad=0.25,
    )


def test_study_counts_detection_failures_and_records_thresholds_first(tmp_path):
    data = make_data(tmp_path / "data", blind={(i, 0) for i in range(0, 40, 4)})
    out = tmp_path / "out"
    seen = []

    def watching(image):
        names = ("manifest.json", "thresholds.json")
        seen.append(tuple((out / name).exists() for name in names))
        return detector(image)

    results = run(data, out, watching)
    # Every image is detected once: 80 calibration ones before thresholds exist.
    assert seen == [(True, False)] * 80 + [(True, True)] * 80

    manifest = json.loads((out / "manifest.json").read_text())
    calibration = set(manifest["splits"]["calibration"])
    evaluation = set(manifest["splits"]["evaluation"])
    assert len(calibration) == len(evaluation) == 20 and not calibration & evaluation
    assert len(manifest["images_sha256"]) == 160

    detection = results["failure_to_detect"]
    assert detection["calibration"]["failed"] + detection["evaluation"]["failed"] == 10
    missing = results["pairs_without_score"]["evaluation"]
    assert missing["pairs"] == 20 * 4 + 1400 and missing["no_score"] > 0
    assert missing["no_score"] == (
        missing["genuine_no_score"] + missing["impostor_no_score"]
    )
    assert results["pose_unknown_pairs"] == missing["no_score"]

    slices = results["models"]["one"]["slices"]
    assert set(slices) == {*fv.CONDITIONS, *fv.POSE_GROUPS}
    for condition in fv.CONDITIONS:  # no pair is dropped from any condition
        assert slices[condition]["pairs"] == missing["pairs"]
        assert slices[condition]["no_score"] == missing["no_score"]
    clean = slices["clean"]
    assert clean["metrics"]["genuine_inconclusive"] >= (
        missing["genuine_no_score"] / 80
    )
    assert set(clean["intervals"]) == set(clean["metrics"])
    assert sum(slices[g]["pairs"] for g in fv.POSE_GROUPS) == (
        missing["pairs"] - missing["no_score"]
    )

    assert results["matches_plan"] is False and results["valid"] is False
    for name in ("summary.md", "results.json", "thresholds.json", "manifest.json"):
        assert "not video search" in (out / name).read_text()

    with pytest.raises(SystemExit, match="runs once"):
        run(data, out)


def test_evaluation_images_do_not_move_the_thresholds(tmp_path):
    data = make_data(tmp_path / "data")
    run(data, tmp_path / "first")
    manifest = json.loads((tmp_path / "first" / "manifest.json").read_text())
    for name in manifest["splits"]["evaluation"]:
        for path in (data / name).glob("*.png"):
            Image.new("RGB", (16, 16), (200, 100, 0)).save(path)
    run(data, tmp_path / "second")
    first, second = (
        json.loads((tmp_path / d / "thresholds.json").read_text())
        for d in ("first", "second")
    )
    assert first["models"] == second["models"]
    assert first["pose_cuts"] == second["pose_cuts"]


def test_pilot_only_reports_detection(tmp_path):
    data = make_data(tmp_path / "data", blind={(i, 0) for i in range(40)})
    report = fv.run_pilot(
        data, detector, 80, tmp_path / "out", settings=SETTINGS, pad=0.25
    )
    assert report["detected"] == 60 and report["detection_rate"] == 0.75
    assert not report["meets_95_percent"] and len(report["failed_images"]) == 20
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == ["pilot.json", "pilot.md"]
    assert "not video search" in (tmp_path / "out" / "pilot.md").read_text()
    with pytest.raises(SystemExit):
        fv.run_pilot(data, detector, 81, tmp_path, settings=SETTINGS, pad=0.25)


def test_missing_paths_are_explained_before_opencv_is_needed(tmp_path):
    data = make_data(tmp_path / "data")
    model = tmp_path / "yunet.onnx"
    model.write_bytes(b"stand-in")
    pointer = tmp_path / "pointer.onnx"
    pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    absent = str(tmp_path / "absent.onnx")
    base = ["--data", str(data), "--yunet", str(model)]
    for argv, message in [
        (["--data", str(tmp_path / "no")], "dataset folder not found"),
        (["--data", str(data)], "--yunet is required"),
        (["--data", str(data), "--yunet", absent], "yunet model file not found"),
        (base, "--sface is required"),
        (base + ["--sface", str(pointer)], "Git LFS pointer"),
        (base + ["--sface", str(model), "--arcface", absent], "arcface model file"),
    ]:
        with pytest.raises(SystemExit, match=message):
            fv.main(argv)
    with pytest.raises(SystemExit, match="identity folders"):
        fv.select_images(data, 41, 4, seed=7)
    assert "cv2" not in sys.modules


def test_selection_is_seeded(tmp_path):
    data = make_data(tmp_path / "data")
    first = fv.select_images(data, 10, 2, seed=1)
    assert first == fv.select_images(data, 10, 2, seed=1)
    assert first != fv.select_images(data, 10, 2, seed=2)
    assert len(first) == 10 and all(len(files) == 2 for files in first.values())


def test_conditions_padding_and_pose():
    crop = np.random.default_rng(0).integers(0, 256, (112, 112, 3), dtype=np.uint8)
    for name in fv.CONDITIONS:
        out = fv.apply_condition(crop, name)
        assert out.shape == crop.shape and out.dtype == np.uint8
    assert fv.apply_condition(crop, "low_light").mean() < crop.mean()
    hidden = fv.apply_condition(crop, "occlusion")
    assert not hidden[74:].any() and np.array_equal(hidden[:74], crop[:74])
    assert fv.apply_condition(crop, "lowres_14").std() < crop.std()
    padded = fv.pad_image(crop, 0.25)
    assert padded.shape == (168, 168, 3) and not padded[:28].any()
    assert fv.yaw_proxy(face_row(5.0)) == 0
    assert fv.yaw_proxy(face_row(6.5)) == pytest.approx(0.25)
