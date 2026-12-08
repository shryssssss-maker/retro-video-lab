"""Scoring on small cases whose counts are worked out by hand.

Frames are 40x40. The target is a 12x12 square (144 pixels, so "visible");
the other subject is a separate 12x12 square.
"""

import pytest

from retro.evaluate import aggregate, find_runs, score_unit
from retro.predictions import Frame

H = 40


def box(x, y, width, height):
    return [(c * H + y, c * H + y + height) for c in range(x, x + width)]


TARGET = box(0, 0, 12, 12)
OTHER = box(20, 20, 12, 12)
HALF = box(0, 0, 6, 12)  # 72 of the target's 144 pixels: IoU exactly 0.5
TINY = box(0, 0, 9, 9)  # 81 pixels: "ignore"

# One letter per frame. Ground truth: V visible, i tiny, - absent.
TRUTH = {"V": {1: TARGET, 2: OTHER}, "i": {1: TINY, 2: OTHER}, "-": {2: OTHER}}
# Predictions: T on target, H half of it, O on the other subject,
# n not visible, u uncertain, x not processed.
PREDICTIONS = {
    "T": ("visible_prediction", TARGET),
    "H": ("visible_prediction", HALF),
    "O": ("visible_prediction", OTHER),
    "n": ("not_visible_prediction", None),
    "u": ("uncertain", None),
    "x": ("not_processed", None),
}


def score(truth, predicted, k):
    """k is the reference frame; it must be a V and is never scored."""
    frames = [
        Frame(*PREDICTIONS[letter], t_us=index * 50_000)
        for index, letter in enumerate(predicted)
    ]
    return score_unit([TRUTH[letter] for letter in truth], 1, k, frames)


def row(result, threshold="0.5", segment="all"):
    counts = result["segments"][segment]["counts"]
    r = counts["thresholds"][threshold]
    return r["tp"], r["fp"], r["fn"], counts["tn"]


def values(result, threshold="0.5", segment="all"):
    m = result["segments"][segment]["metrics"]
    r = m["thresholds"][threshold]
    return r["precision"], r["recall"], r["f1"]


def test_perfect():
    result = score("VVVV----", "TTTTnnnn", k=0)
    assert row(result) == (3, 0, 0, 4)
    assert values(result) == (1.0, 1.0, 1.0)
    metrics = result["segments"]["all"]["metrics"]
    assert (metrics["mean_iou"], metrics["coverage"]) == (1.0, 1.0)


def test_all_negative():
    result = score("VVVV----", "nnnnnnnn", k=0)
    assert row(result) == (0, 0, 3, 4)
    assert values(result) == (None, 0.0, 0.0)
    assert result["segments"]["all"]["metrics"]["mean_iou"] == 0.0


def test_all_positive():
    result = score("VVVV----", "TTTTTTTT", k=0)
    assert row(result) == (3, 4, 0, 0)
    assert values(result) == (3 / 7, 1.0, 6 / 10)


def test_one_miss_and_one_false_positive():
    result = score("VVVVV---", "TTnTTTnn", k=0)
    assert row(result) == (3, 1, 1, 2)
    assert values(result) == (0.75, 0.75, 0.75)


def test_wrong_subject_is_never_correct():
    result = score("VVV--", "TOOOn", k=0)
    assert row(result) == (0, 3, 2, 1)
    counts = result["segments"]["all"]["counts"]
    assert counts["thresholds"]["0.5"]["wrong_subject"] == 3
    rates = result["segments"]["all"]["metrics"]["thresholds"]["0.5"]
    assert rates["wrong_subject_rate"] == 1.0
    assert values(result) == (0.0, 0.0, 0.0)


def test_uncertain_and_unprocessed():
    result = score("VVV--", "Tuxux", k=0)
    assert row(result) == (0, 0, 2, 0)
    counts = result["segments"]["all"]["counts"]
    assert counts["unresolved_absent"] == 2
    assert result["segments"]["all"]["metrics"]["coverage"] == 0.0


def test_exactly_on_the_threshold_counts():
    result = score("VV", "TH", k=0)
    assert row(result, "0.5") == (1, 0, 0, 0)
    assert row(result, "0.75") == (0, 1, 1, 0)
    assert result["segments"]["all"]["metrics"]["mean_iou"] == 0.5


def test_empty_ground_truth_gives_null_recall():
    frames = [Frame("visible_prediction", TARGET, i) for i in range(3)]
    result = score_unit([{}, {}, {}], 1, 0, frames)
    assert row(result) == (0, 2, 0, 0)
    assert values(result) == (0.0, None, 0.0)
    assert result["segments"]["all"]["metrics"]["mean_iou"] is None
    assert result["segments"]["before_k"]["metrics"]["coverage"] is None


def test_reference_and_ignore_frames_are_not_scored():
    result = score("ViVi", "OOOO", k=0)
    counts = result["segments"]["all"]["counts"]
    assert (counts["frames"], counts["scored"], counts["ignore"]) == (3, 1, 2)
    assert row(result) == (0, 1, 1, 0)


def test_before_and_after_the_reference_frame():
    result = score("VVVVVV", "TTTTnn", k=2)
    assert row(result, segment="before_k") == (2, 0, 0, 0)
    assert row(result, segment="after_k") == (1, 0, 2, 0)
    assert row(result, segment="all") == (3, 0, 2, 0)


def test_neutral_frames_do_not_break_runs_and_are_trimmed():
    positive = [False, True, False, True, False, False, True, False]
    neutral = [True, False, True, False, False, True, False, True]
    assert find_runs(positive, neutral) == [(1, 4), (6, 7)]


def test_late_start_and_early_end():
    #             frame  0123456789
    result = score("--VVVVVV--", "nnnnTTTnnn", k=5)
    for kind in ("correct", "reported"):
        (pair,) = result["runs"][kind]["pairs"]
        assert pair["true"] == [2, 8]
        assert pair["predicted"] == [4, 7]
        assert (pair["start_error_frames"], pair["end_error_frames"]) == (2, -1)
        assert (pair["start_error_s"], pair["end_error_s"]) == (0.1, -0.05)


def test_early_report_shows_only_in_reported_runs():
    #             frame  0123456789
    result = score("---VVVVV--", "nTTTTTTTTn", k=5)
    (correct,) = result["runs"]["correct"]["pairs"]
    assert (correct["start_error_frames"], correct["end_error_frames"]) == (0, 0)
    (reported,) = result["runs"]["reported"]["pairs"]
    assert (reported["start_error_frames"], reported["end_error_frames"]) == (-2, 1)


def test_wrong_subject_run_pairs_with_nothing():
    #             frame  0123456789
    result = score("VVVV--VVVV", "TTTTnnOOOO", k=0)
    assert result["runs"]["correct"]["summary"]["pairs"] == 1
    assert result["runs"]["correct"]["summary"]["unpaired_true_runs"] == 1
    reported = result["runs"]["reported"]["summary"]
    assert reported["pairs"] == 1
    assert reported["unpaired_true_runs"] == 1
    assert reported["unpaired_predicted_runs"] == 1


def test_each_run_is_paired_once_largest_first():
    #             frame  0123456789
    result = score("VVVVVVVVVV", "TTnTTTTTnn", k=9)
    report = result["runs"]["correct"]
    assert report["predicted_runs"] == [[0, 2], [3, 8]]
    assert [p["predicted"] for p in report["pairs"]] == [[3, 8]]
    assert report["summary"]["unpaired_predicted_runs"] == 1


def test_micro_and_macro():
    first = score("VVVVVV", "TTTTTT", k=0)  # 5 TP
    second = score("VV----", "Tnnnnn", k=0)  # 1 FN, precision undefined
    out = aggregate([first, second])["segments"]["all"]
    assert out["micro"]["thresholds"]["0.5"]["recall"] == pytest.approx(5 / 6)
    macro = out["macro"]["thresholds"]["0.5"]
    assert macro["recall"] == {"mean": 0.5, "units": 2}
    assert macro["precision"] == {"mean": 1.0, "units": 1}
