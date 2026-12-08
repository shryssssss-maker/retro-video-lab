"""Run the two-image face verification study in docs/face-verification-plan.md, on CPU.

Rendered faces of fictional identities only. This is NOT video search.

    python scripts/face_verify.py --data DIGIFACE --yunet YUNET.onnx --pilot 50
    python scripts/face_verify.py --data DIGIFACE --yunet YUNET.onnx \
        --sface SFACE.onnx --arcface w600k_r50.onnx

DIGIFACE is a folder of identity folders holding PNG files. Nothing is downloaded.
OpenCV is imported only when a model is built, so tests can use stand-ins.

Preprocessing, as read on 9 December 2026:
- crop: 112x112, five-point ArcFace template. OpenCV's FaceRecognizerSF.alignCrop
  (face_recognize.cpp) and InsightFace's face_align.py use the same points.
- SFace: FaceRecognizerSF.feature takes the BGR crop; it swaps to RGB itself.
- w600k_r50: RGB, (x - 127.5) / 127.5. InsightFace's arcface_onnx.py uses this
  unless the graph starts with Sub and Mul nodes. Not checked on the file itself.
"""

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retro import verification as v  # noqa: E402

STATEMENT = (
    "This is a two-image verification study: do these two rendered faces show the "
    "same fictional identity? It is not video search. It takes no query portrait "
    "into a recording and links no face to a body track. CR-01, CR-02 and CR-03 in "
    "docs/requirements.md remain unmet, whatever its results. Nothing here carries "
    "over to real faces."
)
SEED = 20261209
PLAN = {
    "identities": 1000,
    "images_per_identity": 8,
    "calibration_identities": 500,
    "genuine_per_identity": 10,
    "impostors": 50000,
    "resamples": 1000,
    "seed": SEED,
}
TARGET_FAR, TARGET_FRR = 0.001, 0.02
CROP = 112
CONDITIONS = ("clean", "lowres_56", "lowres_28", "lowres_14", "low_light", "occlusion")
POSE_GROUPS = ("pose_low", "pose_mid", "pose_high")
ROC_POINTS = 400


# ---------------------------------------------------------------- data


def _digest(*parts):
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def select_images(data, identities, per_identity, seed):
    """{identity: [relative path]}: seeded choice among folders with enough PNGs."""
    data = Path(data)
    if not data.is_dir():
        raise SystemExit(f"dataset folder not found: {data}")
    usable = {}
    for folder in sorted(p for p in data.iterdir() if p.is_dir()):
        files = sorted(f"{folder.name}/{p.name}" for p in folder.glob("*.png"))
        if len(files) >= per_identity:
            usable[folder.name] = files
    if len(usable) < identities:
        raise SystemExit(
            f"{data} has {len(usable)} identity folders with at least {per_identity} "
            f"PNG files; {identities} are needed"
        )
    chosen = sorted(usable, key=lambda n: _digest(seed, "select-identity", n))
    return {
        name: sorted(
            sorted(usable[name], key=lambda f: _digest(seed, "select-image", f))[
                :per_identity
            ]
        )
        for name in sorted(chosen[:identities])
    }


def load_bgr(path):
    with Image.open(path) as image:
        return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])


def pad_image(image, fraction):
    """Black border before detection; the released images are tight crops."""
    y, x = (round(side * fraction) for side in image.shape[:2])
    return np.pad(image, ((y, y), (x, x), (0, 0)))


def apply_condition(crop, name):
    """Degrade an aligned crop. Channel order does not matter."""
    if name == "clean":
        return crop
    if name.startswith("lowres_"):
        size = int(name.split("_")[1])
        small = Image.fromarray(crop).resize((size, size), Image.Resampling.BILINEAR)
        return np.array(small.resize(crop.shape[1::-1], Image.Resampling.BILINEAR))
    if name == "low_light":
        return np.round(255 * (crop / 255.0) ** 2.5).astype(np.uint8)
    if name == "occlusion":
        out = crop.copy()
        out[crop.shape[0] * 2 // 3 :] = 0
        return out
    raise ValueError(f"unknown condition {name!r}")


def yaw_proxy(face):
    """How far the nose sits from midway between the eyes, along the eye line.

    face is a YuNet row: box (0-3), right eye, left eye, nose, mouth corners
    (4-13), score. 0 means central. This is not an angle.
    """
    right, left, nose = (np.asarray(face[i : i + 2], float) for i in (4, 6, 8))
    axis = left - right
    length = float(axis @ axis)
    if not length:
        return None
    return abs(float((nose - right) @ axis) / length - 0.5)


# ---------------------------------------------------------------- models


def _cv2():
    try:
        import cv2
    except ImportError:
        raise SystemExit(
            "OpenCV is not installed in this environment "
            "(opencv-python-headless); the study cannot run without it"
        ) from None
    return cv2


def require_model(path, label):
    if path is None:
        raise SystemExit(f"--{label} is required: give the path to the ONNX file")
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"{label} model file not found: {path}")
    with open(path, "rb") as handle:
        head = handle.read(64)
    if head.startswith(b"version https://git-lfs"):
        raise SystemExit(f"{path} is a Git LFS pointer, not the {label} model")
    if path.suffix.lower() != ".onnx":
        raise SystemExit(f"{label} needs an .onnx file (extract archives): {path}")
    return path


def yunet_detector(path, score_threshold):
    cv2 = _cv2()
    net = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold)

    def detect(image):
        net.setInputSize((image.shape[1], image.shape[0]))
        _, faces = net.detect(image)
        if faces is None or not len(faces):
            return None
        return max(faces, key=lambda row: row[14])

    return detect


def sface_models(path):
    """(aligner, embedder). SFace's alignCrop makes the crop for both models."""
    cv2 = _cv2()
    net = cv2.FaceRecognizerSF.create(str(path), "")
    return net.alignCrop, lambda crop: net.feature(crop).copy()


def arcface_embedder(path):
    cv2 = _cv2()
    try:
        net = cv2.dnn.readNetFromONNX(str(path))
    except cv2.error as error:
        raise SystemExit(
            f"OpenCV cannot load {path} (the plan's fallback, onnxruntime, is not "
            f"implemented here): {error}"
        ) from None

    def embed(crop):
        blob = cv2.dnn.blobFromImage(
            crop, 1 / 127.5, (CROP, CROP), (127.5, 127.5, 127.5), swapRB=True
        )
        net.setInput(blob)
        return net.forward().copy()

    return embed


# ---------------------------------------------------------------- scoring


def _unit(vector):
    vector = np.asarray(vector, float).ravel()
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or not norm:
        raise ValueError("an embedder returned a zero or non-finite vector")
    return vector / norm


def embed_images(data, images, variants_for, detector, aligner, embedders, pad):
    """Detect and align each image once, then embed it with every model.

    Returns {model: {(image, condition): vector}}, {image: yaw proxy} and the
    images with no face. Degraded versions are made only for variants_for.
    """
    vectors = {model: {} for model in embedders}
    yaw, failed = {}, []
    for image in images:
        padded = pad_image(load_bgr(Path(data) / image), pad)
        face = detector(padded)
        if face is None:
            failed.append(image)
            continue
        yaw[image] = yaw_proxy(face)
        crop = aligner(padded, face)
        for condition in CONDITIONS if image in variants_for else CONDITIONS[:1]:
            version = apply_condition(crop, condition)
            for model, embed in embedders.items():
                vectors[model][image, condition] = _unit(embed(version))
    return vectors, yaw, failed


def score_pairs(pairs, vectors, condition):
    """[(score or None, identity_a, identity_b)]: one row per pair, none dropped."""
    rows = []
    for pair in pairs:
        a = vectors.get((pair.image_a, "clean"))
        b = vectors.get((pair.image_b, condition))
        score = None if a is None or b is None else float(a @ b)
        rows.append((score, pair.identity_a, pair.identity_b))
    return rows


def pose_group(pair, yaw, cuts):
    """Group by the more turned face of the pair; None if either has no pose."""
    values = [yaw.get(pair.image_a), yaw.get(pair.image_b)]
    if None in values:
        return None
    return POSE_GROUPS[sum(max(values) > cut for cut in cuts)]


def missing_counts(rows):
    return {
        "pairs": len(rows),
        "no_score": sum(s is None for s, _, _ in rows),
        "genuine_no_score": sum(s is None and a == b for s, a, b in rows),
        "impostor_no_score": sum(s is None and a != b for s, a, b in rows),
    }


def evaluate_slice(rows, thresholds, resamples, seed):
    """Point values and identity-bootstrap intervals for one model and slice."""
    # Pre-sorted by score, so that the sort inside every resample's ROC is cheap.
    rows = sorted(rows, key=lambda r: math.inf if r[0] is None else -r[0])

    def statistic(trials, weights):
        kept = [i for i, (score, _) in enumerate(trials) if score is not None]
        scored = [trials[i] for i in kept]
        w = [weights[i] for i in kept]
        result = {
            "eer": v.eer(scored, w),
            "tar_at_far_1e-2": v.tar_at_far(scored, 1e-2, w),
            "tar_at_far_1e-3": v.tar_at_far(scored, 1e-3, w),
        }
        result.update(v.decision_rates(trials, thresholds, weights))
        return result

    out = {**missing_counts(rows), "metrics": None, "intervals": None, "roc": None}
    trials = [(score, a == b) for score, a, b in rows]
    try:
        out["metrics"] = statistic(trials, [1] * len(trials))
        points = v.roc([t for t in trials if t[0] is not None])
        step = max(1, len(points) // ROC_POINTS)
        thinned = points[::step] + ([points[-1]] if (len(points) - 1) % step else [])
        out["roc"] = [
            [t if math.isfinite(t) else None, far, tar] for t, far, tar in thinned
        ]
        out["intervals"] = v.bootstrap_identities(
            rows, statistic, resamples=resamples, seed=seed
        )
    except ValueError as error:
        out["note"] = str(error)
    return out


def failure_to_detect(images_by_identity, failed, resamples, seed):
    failed = set(failed)
    rows = [
        (float(image in failed), name, name)
        for name, images in images_by_identity.items()
        for image in images
    ]

    def statistic(trials, weights):
        total = sum(weights)
        if not total:
            raise ValueError("no images")
        return {"rate": sum(s * w for (s, _), w in zip(trials, weights)) / total}

    interval = v.bootstrap_identities(rows, statistic, resamples=resamples, seed=seed)
    return {
        "images": len(rows),
        "failed": len(failed),
        "rate": len(failed) / len(rows),
        "interval": interval["rate"],
        "failed_images": sorted(failed),
    }


# ---------------------------------------------------------------- reports


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, allow_nan=False), encoding="utf-8")


def _cell(result, key):
    if result["metrics"] is None:
        return "n/a"
    text = f"{result['metrics'][key]:.4f}"
    if result["intervals"] is None:
        return text + " (no interval)"
    low, high = result["intervals"][key]
    return f"{text} [{low:.4f}, {high:.4f}]"


def summary_markdown(results):
    columns = [
        ("EER", "eer"),
        ("TAR@FAR 1e-2", "tar_at_far_1e-2"),
        ("TAR@FAR 1e-3", "tar_at_far_1e-3"),
        *(
            (f"{group[:3]} {decision[:4]}", f"{group}_{decision}")
            for group in ("genuine", "impostor")
            for decision in (v.SAME, v.DIFFERENT, v.INCONCLUSIVE)
        ),
    ]
    ftd = results["failure_to_detect"]["evaluation"]
    low, high = ftd["interval"]
    lines = [
        "# Face verification on rendered faces",
        "",
        f"**{STATEMENT}**",
        "",
        f"- Planned sizes and seed: {'yes' if results['matches_plan'] else 'NO'}",
        f"- Valid by the automatic checks: {'yes' if results['valid'] else 'NO'} "
        "(also needs tests/test_verification.py to pass)",
        f"- Failure to detect, evaluation images: {ftd['failed']} of {ftd['images']} "
        f"= {ftd['rate']:.4f} [{low:.4f}, {high:.4f}]",
    ]
    for split, counts in results["pairs_without_score"].items():
        lines.append(
            f"- {split} pairs with no score (no face): {counts['no_score']} of "
            f"{counts['pairs']} ({counts['genuine_no_score']} genuine, "
            f"{counts['impostor_no_score']} impostor); counted as inconclusive"
        )
    lines.append(
        f"- Evaluation pairs with no pose group: {results['pose_unknown_pairs']}"
    )
    for model, entry in results["models"].items():
        t = entry["thresholds"]
        lines += [
            "",
            f"## {model}",
            "",
            f"Thresholds from calibration only: same >= {t['same']:.4f}, different < "
            f"{t['different']:.4f}. Usable on these renders: "
            f"{'yes' if entry['usable'] else 'no'}.",
            "",
            "| slice | pairs | no score | " + " | ".join(c for c, _ in columns) + " |",
            "|---" * (len(columns) + 3) + "|",
        ]
        for name, result in entry["slices"].items():
            cells = [name, str(result["pairs"]), str(result["no_score"])]
            cells += [_cell(result, key) for _, key in columns]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Values are point estimates with 95 % identity-bootstrap intervals. EER and "
        "TAR use scored pairs only; decision shares include pairs with no score. "
        "Pose groups are observed, from a landmark proxy, not controlled angles.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- runs


def run_pilot(data, detector, count, out, *, settings, pad):
    """Detection rate on calibration images. No embedding, no score."""
    images = select_images(
        data, settings["identities"], settings["images_per_identity"], settings["seed"]
    )
    calibration, _ = v.split_identities(
        images, settings["calibration_identities"], settings["seed"]
    )
    pool = [image for name in calibration for image in images[name]]
    if not 0 < count <= len(pool):
        raise SystemExit(f"--pilot must be between 1 and {len(pool)}")
    pool.sort(key=lambda image: _digest(settings["seed"], "pilot", image))
    chosen = pool[:count]
    failed = [
        image
        for image in chosen
        if detector(pad_image(load_bgr(Path(data) / image), pad)) is None
    ]
    rate = (count - len(failed)) / count
    report = {
        "statement": STATEMENT,
        "images": count,
        "detected": count - len(failed),
        "detection_rate": rate,
        "meets_95_percent": rate >= 0.95,
        "pad": pad,
        "failed_images": sorted(failed),
    }
    _write_json(Path(out) / "pilot.json", report)
    (Path(out) / "pilot.md").write_text(
        f"# Detection pilot\n\n**{STATEMENT}**\n\n"
        f"Face found in {report['detected']} of {count} calibration images "
        f"({rate:.1%}); the plan asks for at least 95 %. Padding {pad}.\n",
        encoding="utf-8",
    )
    return report


def run_study(
    data, detector, aligner, embedders, out, *, settings, pad, provenance=None
):
    """Manifest, then calibration, then thresholds on disk, then evaluation."""
    out = Path(out)
    for name in ("thresholds.json", "results.json"):
        if (out / name).exists():
            raise SystemExit(
                f"{out / name} exists: evaluation runs once. Keep that run; do not "
                "retune and repeat"
            )
    seed = settings["seed"]
    images = select_images(
        data, settings["identities"], settings["images_per_identity"], seed
    )
    splits = dict(
        zip(
            ("calibration", "evaluation"),
            v.split_identities(images, settings["calibration_identities"], seed),
        )
    )
    by_split = {s: {n: images[n] for n in names} for s, names in splits.items()}
    pairs = {
        s: v.generate_pairs(
            chosen, settings["genuine_per_identity"], settings["impostors"], seed
        )
        for s, chosen in by_split.items()
    }
    matches_plan = all(settings[key] == value for key, value in PLAN.items())
    header = {
        "statement": STATEMENT,
        "settings": dict(settings, pad=pad),
        "matches_plan": matches_plan,
        "provenance": provenance or {},
    }
    _write_json(
        out / "manifest.json",
        {
            **header,
            "splits": splits,
            "images_sha256": {
                f: file_sha256(Path(data) / f) for fs in images.values() for f in fs
            },
            "pairs": {
                s: {"count": len(p), "sha256": _digest(*itertools.chain(*p))}
                for s, p in pairs.items()
            },
        },
    )

    def embed(split, variants_for):
        files = [f for fs in by_split[split].values() for f in fs]
        return embed_images(
            data, files, variants_for, detector, aligner, embedders, pad
        )

    # Calibration: clean pairs of calibration identities only.
    vectors, yaw, failed_calibration = embed("calibration", set())
    thresholds, missing = {}, {}
    for model in embedders:
        rows = score_pairs(pairs["calibration"], vectors[model], "clean")
        missing["calibration"] = missing_counts(rows)
        try:
            thresholds[model] = v.calibrate(
                [(s, a == b) for s, a, b in rows if s is not None],
                TARGET_FAR,
                TARGET_FRR,
            )
        except ValueError as error:
            raise SystemExit(f"calibration failed for {model}: {error}") from None
    proxies = [value for value in yaw.values() if value is not None]
    cuts = [float(c) for c in np.quantile(proxies, [1 / 3, 2 / 3])]
    _write_json(
        out / "thresholds.json",
        {
            **header,
            "target_far": TARGET_FAR,
            "target_frr": TARGET_FRR,
            "pose_cuts": cuts,
            "models": {m: t._asdict() for m, t in thresholds.items()},
        },
    )

    # Evaluation, once, with the thresholds above.
    second = {pair.image_b for pair in pairs["evaluation"]}
    vectors, yaw, failed_evaluation = embed("evaluation", second)
    groups = [pose_group(pair, yaw, cuts) for pair in pairs["evaluation"]]
    resamples = settings["resamples"]
    models = {}
    for model in embedders:
        slices = {}
        for condition in CONDITIONS:
            rows = score_pairs(pairs["evaluation"], vectors[model], condition)
            if condition == "clean":
                clean = rows
                missing["evaluation"] = missing_counts(rows)
            slices[condition] = evaluate_slice(
                rows, thresholds[model], resamples, seed
            )
        for name in POSE_GROUPS:
            rows = [row for row, group in zip(clean, groups) if group == name]
            slices[name] = evaluate_slice(rows, thresholds[model], resamples, seed)
        m = slices["clean"]["metrics"]
        models[model] = {
            "thresholds": thresholds[model]._asdict(),
            "usable": bool(
                m
                and m["impostor_same"] <= 2 * TARGET_FAR
                and m["genuine_different"] <= 2 * TARGET_FRR
                and m["genuine_same"] >= 0.8
            ),
            "slices": slices,
        }

    detection = {
        "calibration": failure_to_detect(
            by_split["calibration"], failed_calibration, resamples, seed
        ),
        "evaluation": failure_to_detect(
            by_split["evaluation"], failed_evaluation, resamples, seed
        ),
    }
    checks = {
        "detection_failure_at_most_5_percent": detection["evaluation"]["rate"] <= 0.05,
        "every_number_has_an_interval": all(
            result["intervals"] is not None
            for entry in models.values()
            for result in entry["slices"].values()
        ),
    }
    results = {
        **header,
        "valid": matches_plan and all(checks.values()),
        "checks": checks,
        "failure_to_detect": detection,
        "pairs_without_score": missing,
        "pose_cuts": cuts,
        "pose_unknown_pairs": groups.count(None),
        "models": models,
    }
    _write_json(out / "results.json", results)
    (out / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=STATEMENT)
    parser.add_argument("--data", required=True, help="folder of identity folders")
    parser.add_argument("--yunet", help="YuNet ONNX file")
    parser.add_argument("--sface", help="SFace ONNX file")
    parser.add_argument("--arcface", help="buffalo_l w600k_r50.onnx")
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "face"))
    parser.add_argument("--pilot", type=int, help="only report detection on N images")
    parser.add_argument("--pad", type=float, default=0.25, help="border per side")
    parser.add_argument("--score-threshold", type=float, default=0.9, help="YuNet")
    for key, value in PLAN.items():
        parser.add_argument(f"--{key.replace('_', '-')}", type=int, default=value)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    settings = {key: getattr(args, key) for key in PLAN}
    # Check every path before OpenCV is imported or anything is computed.
    if not Path(args.data).is_dir():
        raise SystemExit(f"dataset folder not found: {args.data}")
    paths = {"yunet": require_model(args.yunet, "yunet")}
    if args.pilot is None:
        paths["sface"] = require_model(args.sface, "sface")
        paths["arcface"] = require_model(args.arcface, "arcface")

    detector = yunet_detector(paths["yunet"], args.score_threshold)
    if args.pilot is not None:
        report = run_pilot(
            args.data, detector, args.pilot, args.out, settings=settings, pad=args.pad
        )
        print(
            f"{STATEMENT}\ndetection rate {report['detection_rate']:.1%} "
            f"({report['detected']} of {report['images']})"
        )
        return
    aligner, sface = sface_models(paths["sface"])
    results = run_study(
        args.data,
        detector,
        aligner,
        {"sface": sface, "buffalo_l_r50": arcface_embedder(paths["arcface"])},
        args.out,
        settings=settings,
        pad=args.pad,
        provenance={
            "opencv": _cv2().__version__,
            "numpy": np.__version__,
            "yunet_score_threshold": args.score_threshold,
            "models_sha256": {k: file_sha256(p) for k, p in paths.items()},
        },
    )
    print(f"{STATEMENT}\nvalid: {results['valid']}\nwritten to {args.out}")


if __name__ == "__main__":
    main()
