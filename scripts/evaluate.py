"""Score prediction files against the frozen manifest (protocol 1.1).

Usage: python scripts/evaluate.py --split development [--out REPORT.json] FILE...
Standard library only. A file for a sequence outside the named split is refused,
so validation and test sequences are never scored by accident.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retro import dataset, predictions  # noqa: E402
from retro.evaluate import PROTOCOL_VERSION, aggregate, score_unit  # noqa: E402

SCOPE = (
    "Manually prompted segmentation of a chosen subject. Not portrait recognition, "
    "identity association or person search."
)


def score_files(paths, split, data=dataset.DATA, manifest_path=dataset.MANIFEST):
    manifest, digest = dataset.load_manifest(manifest_path)
    truth, units, seen = {}, [], set()
    for path in paths:
        header, records = predictions.read(path)
        found, record = dataset.find_sequence(manifest, header.get("sequence"))
        if found != split:
            raise predictions.PredictionError(
                f"sequence {record['sequence']} is in {found}, not {split}"
            )
        target = next(
            (
                t
                for t in record["targets"]
                if t["mask_track_id"] == header.get("mask_track_id")
            ),
            None,
        )
        if target is None:
            raise predictions.PredictionError("target is not in the manifest")
        key = record["sequence"], target["mask_track_id"]
        if key in seen:
            raise predictions.PredictionError(f"unit {key} given twice")
        seen.add(key)
        frames = predictions.validate(
            header,
            records,
            expected=dataset.expected_header(digest, record, target),
            frame_count=dataset.FRAMES,
            height=dataset.HEIGHT,
            width=dataset.WIDTH,
        )
        if record["sequence"] not in truth:
            truth[record["sequence"]] = dataset.load_ground_truth(record, data)
        unit = score_unit(
            truth[record["sequence"]],
            target["mask_track_id"],
            target["reference_frame"],
            frames,
        )
        unit.update(
            sequence=record["sequence"],
            mask_track_id=target["mask_track_id"],
            reference_frame=target["reference_frame"],
            target_source=header["target_source"],
            producer=header["producer"],
        )
        units.append(unit)
    expected_units = sum(len(r["targets"]) for r in manifest["splits"][split])
    return {
        "scope": SCOPE,
        "protocol_version": PROTOCOL_VERSION,
        "manifest_sha256": digest,
        "split": split,
        "units_scored": len(units),
        "units_in_split": expected_units,
        "clips": len({u["sequence"] for u in units}),
        "aggregate": aggregate(units),
        "units": units,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--split", required=True, choices=("development", "validation", "test")
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        report = score_files(args.files, args.split)
    except (predictions.PredictionError, KeyError, ValueError, OSError) as error:
        raise SystemExit(f"rejected: {error}")
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    whole = report["aggregate"]["segments"]["all"]["micro"]
    print(f"scored {report['units_scored']} of {report['units_in_split']} units")
    print(json.dumps(whole, indent=2))


if __name__ == "__main__":
    main()
