"""Scoring (docs/evaluation-protocol.md, version 1.1). Standard library only."""

import math
from statistics import mean, median

from .masks import area, intersection

PROTOCOL_VERSION = "1.1"
A_MIN = 100
THRESHOLDS = {"0.5": (1, 2), "0.75": (3, 4)}  # name: IoU as a fraction
PRIMARY = "0.5"
SEGMENTS = ("all", "before_k", "after_k")
COMMON = (
    "frames",
    "scored",
    "ignore",
    "visible",
    "absent",
    "predicted_masks",
    "definite",
    "tn",
    "unresolved_absent",
    "iou_sum",
)
PER_THRESHOLD = ("tp", "fp", "fn", "wrong_subject")
DEFINITE = ("visible_prediction", "not_visible_prediction")


def _empty_counts():
    counts = dict.fromkeys(COMMON, 0)
    counts["thresholds"] = {t: dict.fromkeys(PER_THRESHOLD, 0) for t in THRESHOLDS}
    return counts


def _at_least(shared, union, threshold):
    numerator, denominator = THRESHOLDS[threshold]
    return union > 0 and shared * denominator >= union * numerator


def _overlap(a, b):
    shared = intersection(a, b)
    return shared, area(a) + area(b) - shared


def _score_frame(masks, target_id, prediction):
    """Counts contributed by one frame, and whether it is a primary TP."""
    counts = _empty_counts()
    counts["frames"] = 1
    target = masks.get(target_id, [])
    size = area(target)
    if 0 < size < A_MIN:
        counts["ignore"] = 1
        return counts, False
    visible = size >= A_MIN
    predicted = prediction.runs if prediction.status == "visible_prediction" else None
    counts["scored"] = 1
    counts["visible" if visible else "absent"] = 1
    counts["definite"] = int(prediction.status in DEFINITE)
    counts["predicted_masks"] = int(predicted is not None)
    if not visible:
        if prediction.status == "not_visible_prediction":
            counts["tn"] = 1
        elif predicted is None:
            counts["unresolved_absent"] = 1

    shared = union = 0
    others = []
    if predicted is not None:
        shared, union = _overlap(predicted, target)
        others = [
            _overlap(predicted, runs) for i, runs in masks.items() if i != target_id
        ]
    if visible and union:
        counts["iou_sum"] = shared / union

    for name, row in counts["thresholds"].items():
        matched = visible and _at_least(shared, union, name)
        row["tp"] = int(matched)
        row["fn"] = int(visible and not matched)
        row["fp"] = int(predicted is not None and not matched)
        row["wrong_subject"] = int(
            predicted is not None
            and not _at_least(shared, union, name)
            and any(_at_least(s, u, name) for s, u in others)
        )
    return counts, bool(counts["thresholds"][PRIMARY]["tp"])


def _add(total, counts):
    for key in COMMON:
        total[key] += counts[key]
    for name, row in counts["thresholds"].items():
        for key in PER_THRESHOLD:
            total["thresholds"][name][key] += row[key]


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(counts):
    """Metrics from summed counts; a zero denominator gives None."""
    out = {
        "coverage": _ratio(counts["definite"], counts["scored"]),
        "mean_iou": _ratio(counts["iou_sum"], counts["visible"]),
        "thresholds": {},
    }
    for name, row in counts["thresholds"].items():
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        out["thresholds"][name] = {
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "wrong_subject_rate": _ratio(
                row["wrong_subject"], counts["predicted_masks"]
            ),
        }
    return out


def find_runs(positive, neutral):
    """Runs of positive frames as (start, end); neutral frames do not break one."""
    runs, start, last = [], None, None
    for index, (is_positive, is_neutral) in enumerate(zip(positive, neutral)):
        if is_neutral:
            continue
        if is_positive:
            start = index if start is None else start
            last = index
        elif start is not None:
            runs.append((start, last + 1))
            start = None
    if start is not None:
        runs.append((start, last + 1))
    return runs


def pair_runs(true_runs, predicted_runs, correct):
    """One-to-one pairs (true index, predicted index), most shared TP frames first."""
    candidates = []
    for i, (ts, te) in enumerate(true_runs):
        for j, (ps, pe) in enumerate(predicted_runs):
            weight = sum(correct[max(ts, ps) : max(min(te, pe), max(ts, ps))])
            if weight:
                candidates.append((-weight, ts, ps, i, j))
    used_true, used_predicted, pairs = set(), set(), []
    for *_, i, j in sorted(candidates):
        if i not in used_true and j not in used_predicted:
            used_true.add(i)
            used_predicted.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def _run_report(true_runs, predicted_runs, correct, t_us):
    pairs = []
    for i, j in pair_runs(true_runs, predicted_runs, correct):
        (ts, te), (ps, pe) = true_runs[i], predicted_runs[j]
        pairs.append(
            {
                "true": [ts, te],
                "predicted": [ps, pe],
                "start_error_frames": ps - ts,
                "end_error_frames": pe - te,
                "start_error_s": (t_us[ps] - t_us[ts]) / 1e6,
                "end_error_s": (t_us[pe - 1] - t_us[te - 1]) / 1e6,
            }
        )
    return {
        "true_runs": [list(run) for run in true_runs],
        "predicted_runs": [list(run) for run in predicted_runs],
        "pairs": pairs,
        "summary": summarise_runs(
            pairs, len(true_runs) - len(pairs), len(predicted_runs) - len(pairs)
        ),
    }


def summarise_runs(pairs, unpaired_true, unpaired_predicted):
    summary = {
        "pairs": len(pairs),
        "unpaired_true_runs": unpaired_true,
        "unpaired_predicted_runs": unpaired_predicted,
    }
    for key in ("start_error_frames", "end_error_frames", "start_error_s", "end_error_s"):
        values = [abs(pair[key]) for pair in pairs]
        summary[f"mean_abs_{key}"] = mean(values) if values else None
        summary[f"median_abs_{key}"] = median(values) if values else None
    return summary


def score_unit(ground_truth, target_id, reference_frame, predictions):
    """Score one (clip, target) unit.

    ground_truth: one {mask id: runs} per frame. predictions: one Frame per frame.
    """
    if len(ground_truth) != len(predictions):
        raise ValueError("ground truth and predictions differ in length")
    segments = {name: _empty_counts() for name in SEGMENTS}
    size = len(ground_truth)
    neutral, visible, correct, reported = ([False] * size for _ in range(4))
    for index, (masks, prediction) in enumerate(zip(ground_truth, predictions)):
        if index == reference_frame:
            neutral[index] = True
            continue
        counts, matched = _score_frame(masks, target_id, prediction)
        _add(segments["all"], counts)
        _add(segments["before_k" if index < reference_frame else "after_k"], counts)
        neutral[index] = bool(counts["ignore"])
        visible[index] = bool(counts["visible"])
        correct[index] = matched
        reported[index] = bool(counts["predicted_masks"])

    t_us = [prediction.t_us for prediction in predictions]
    true_runs = find_runs(visible, neutral)
    return {
        "segments": {
            name: {"counts": counts, "metrics": metrics(counts)}
            for name, counts in segments.items()
        },
        "runs": {
            kind: _run_report(true_runs, find_runs(flags, neutral), correct, t_us)
            for kind, flags in (("correct", correct), ("reported", reported))
        },
    }


def _macro(values):
    defined = [v for v in values if v is not None]
    return {"mean": math.fsum(defined) / len(defined) if defined else None, "units": len(defined)}


def aggregate(units):
    """Micro and macro results over the outputs of score_unit."""
    out = {"units": len(units), "segments": {}, "runs": {}}
    for segment in SEGMENTS:
        total = _empty_counts()
        for unit in units:
            _add(total, unit["segments"][segment]["counts"])
        per_unit = [unit["segments"][segment]["metrics"] for unit in units]
        out["segments"][segment] = {
            "counts": total,
            "micro": metrics(total),
            "macro": {
                "coverage": _macro([m["coverage"] for m in per_unit]),
                "mean_iou": _macro([m["mean_iou"] for m in per_unit]),
                "thresholds": {
                    name: {
                        key: _macro([m["thresholds"][name][key] for m in per_unit])
                        for key in ("precision", "recall", "f1", "wrong_subject_rate")
                    }
                    for name in THRESHOLDS
                },
            },
        }
    for kind in ("correct", "reported"):
        reports = [unit["runs"][kind] for unit in units]
        out["runs"][kind] = summarise_runs(
            [pair for report in reports for pair in report["pairs"]],
            sum(r["summary"]["unpaired_true_runs"] for r in reports),
            sum(r["summary"]["unpaired_predicted_runs"] for r in reports),
        )
    return out
