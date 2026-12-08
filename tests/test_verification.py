"""Hand-checked values for retro/verification.py. No images, no models."""

import math

import pytest

from retro import verification as v


def trials(genuine, impostor):
    return [(s, True) for s in genuine] + [(s, False) for s in impostor]


# 4 genuine, 5 impostor. ROC as (FAR, TAR), descending threshold:
# (0,0) (0,.25) (0,.5) (.2,.5) (.2,.75) (.4,.75) (.4,1) (.6,1) (.8,1) (1,1)
DATA = trials([0.9, 0.8, 0.6, 0.4], [0.7, 0.5, 0.3, 0.2, 0.1])
# Same impostors, weaker genuine scores, so that an inconclusive band exists.
BAND = trials([0.9, 0.8, 0.45, 0.2], [0.7, 0.5, 0.3, 0.2, 0.1])

IMAGES = {name: [f"{name}{i}" for i in range(3)] for name in "abcd"}


def test_rates_and_roc():
    assert v.rates(DATA, 0.6) == {"far": 0.2, "tar": 0.75, "frr": 0.25}
    points = v.roc(DATA)
    assert points[0] == (math.inf, 0.0, 0.0)
    assert points[4] == (0.6, 0.2, 0.75)
    assert points[-1] == (0.1, 1.0, 1.0)


def test_tied_scores_move_together():
    assert v.roc(trials([0.5], [0.5]))[1:] == [(0.5, 1.0, 1.0)]
    assert v.eer(trials([0.5], [0.5])) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "far, tar", [(0.0, 0.5), (0.19, 0.5), (0.2, 0.75), (0.4, 1.0), (1.0, 1.0)]
)
def test_tar_at_far(far, tar):
    assert v.tar_at_far(DATA, far) == tar


def test_eer():
    # FRR stays .25 while FAR goes from .2 to .4, so they meet at .25.
    assert v.eer(DATA) == pytest.approx(0.25)
    assert v.eer(trials([0.9, 0.8], [0.2, 0.1])) == 0.0
    assert v.eer(trials([0.1, 0.2], [0.8, 0.9])) == 1.0


def test_weights_count_as_repeats():
    weighted = v.rates(DATA, 0.6, [3, 1, 1, 1, 2, 1, 1, 1, 0])
    assert weighted["tar"] == pytest.approx(5 / 6)  # 3+1+1 of 6
    assert weighted["far"] == pytest.approx(0.4)  # 2 of 5


def test_thresholds():
    t = v.threshold_for_far(DATA, 0.2)
    assert 0.5 < t < 0.5 + 1e-9
    assert v.rates(DATA, t)["far"] == 0.2
    assert v.rates(DATA, 0.5)["far"] == 0.4
    assert v.threshold_for_frr(DATA, 0.25) == 0.6
    assert v.rates(DATA, 0.6)["frr"] == 0.25


def test_threshold_with_tied_impostors_stays_within_target():
    data = trials([0.9], [0.5, 0.5, 0.5, 0.1, 0.1])
    assert v.rates(data, v.threshold_for_far(data, 0.2))["far"] == 0.0


def test_unresolvable_targets_are_refused():
    with pytest.raises(ValueError):
        v.threshold_for_far(DATA, 0.1)  # half a false accept in 5
    with pytest.raises(ValueError):
        v.threshold_for_frr(DATA, 0.1)
    with pytest.raises(ValueError):
        v.roc([(0.5, True)])
    with pytest.raises(ValueError):
        v.roc([(math.nan, True), (0.1, False)])


def test_three_way_decision():
    t = v.calibrate(BAND, 0.2, 0.25)
    assert t.different == 0.45 and 0.5 < t.same < 0.5 + 1e-9
    assert [v.decide(s, t) for s in (0.9, 0.5, 0.45, 0.2, None)] == [
        "same",
        "inconclusive",
        "inconclusive",
        "different",
        "inconclusive",
    ]
    assert v.decision_rates(BAND, t) == {
        "genuine_same": 0.5,
        "genuine_different": 0.25,
        "genuine_inconclusive": 0.25,
        "impostor_same": 0.2,
        "impostor_different": 0.6,
        "impostor_inconclusive": 0.2,
    }
    missing = v.decision_rates(BAND + [(None, True)], t)
    assert missing["genuine_inconclusive"] == 0.4


def test_no_gap_means_no_band():
    t = v.calibrate(DATA, 0.2, 0.25)  # FRR threshold .6 lies above FAR threshold
    assert t.same == t.different
    result = v.decision_rates(DATA, t)
    assert result["impostor_same"] == 0.2
    assert result["genuine_different"] == 0.25
    assert result["genuine_inconclusive"] == 0.0


def test_split_is_disjoint_and_order_free():
    names = [f"id{i}" for i in range(20)]
    calibration, evaluation = v.split_identities(names, 8, seed=1)
    assert (len(calibration), len(evaluation)) == (8, 12)
    assert sorted(calibration + evaluation) == sorted(names)
    assert v.split_identities(names[::-1], 8, seed=1) == (calibration, evaluation)
    assert v.split_identities(names, 8, seed=2) != (calibration, evaluation)
    with pytest.raises(ValueError):
        v.split_identities(names, 20, seed=1)


@pytest.mark.parametrize("impostors", [5, 40, 54])  # sparse, dense, all of them
def test_pairs(impostors):
    pairs = v.generate_pairs(IMAGES, 2, impostors, seed=7)
    genuine = [p for p in pairs if p.same]
    others = [p for p in pairs if not p.same]
    assert len(genuine) == 8 and len(others) == impostors
    unordered = {frozenset((p.image_a, p.image_b)) for p in pairs}
    assert len(unordered) == len(pairs)
    assert all(len(u) == 2 for u in unordered)
    for p in pairs:
        assert p.image_a in IMAGES[p.identity_a]
        assert p.image_b in IMAGES[p.identity_b]
    shuffled = {name: IMAGES[name][::-1] for name in reversed(list(IMAGES))}
    assert v.generate_pairs(shuffled, 2, impostors, seed=7) == pairs


def test_pair_limits():
    assert len(v.generate_pairs(IMAGES, 100, 0, seed=7)) == 12  # 3 per identity
    with pytest.raises(ValueError):
        v.generate_pairs(IMAGES, 1, 55, seed=7)  # 6 identity pairs x 9
    with pytest.raises(ValueError):
        v.generate_pairs({"a": ["x", "x"]}, 1, 0, seed=7)
    assert v.generate_pairs(IMAGES, 1, 5, 1) != v.generate_pairs(IMAGES, 1, 5, 2)


def test_bootstrap_weights_follow_the_identity_draw():
    seen = set()

    def record(_, weights):
        seen.add(tuple(weights))
        return {"n": sum(weights)}

    scored = [(0.9, "a", "a"), (0.8, "b", "b"), (0.1, "a", "b")]
    v.bootstrap_identities(scored, record, resamples=200, seed=3)
    # two draws from {a, b}: both a, both b, or one each
    assert seen == {(2, 0, 0), (0, 2, 0), (1, 1, 1)}


def test_bootstrap_intervals():
    names = [f"id{i}" for i in range(12)]
    scored = [(0.9 if i % 3 else 0.2, n, n) for i, n in enumerate(names)]
    scored += [(0.1, a, b) for a in names for b in names if a < b]

    def at_half(data, weights):
        return v.rates(data, 0.5, weights)

    first = v.bootstrap_identities(scored, at_half, resamples=300, seed=5)
    assert first == v.bootstrap_identities(scored, at_half, resamples=300, seed=5)
    assert first["far"] == (0.0, 0.0)
    low, high = first["tar"]
    assert 0 < low < 8 / 12 < high <= 1


def test_bootstrap_refuses_mostly_empty_resamples():
    scored = [(0.9, "a", "a"), (0.1, "a", "b")]
    with pytest.raises(ValueError):
        v.bootstrap_identities(
            scored, lambda t, w: v.rates(t, 0.5, w), resamples=100, seed=1
        )
