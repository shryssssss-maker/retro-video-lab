"""Two-image face verification protocol (docs/face-verification-plan.md).

Standard library only. No images or models here: the input is identity and image
names, and later the similarity scores. A higher score means more alike, and a
pair is accepted as "same" when score >= threshold.

A trial is (score, same_identity). Optional weights count a trial several times;
the identity bootstrap uses them.
"""

import hashlib
import itertools
import math
import random
from collections import Counter
from typing import NamedTuple

SAME, DIFFERENT, INCONCLUSIVE = "same", "different", "inconclusive"


class Pair(NamedTuple):
    identity_a: str
    image_a: str
    identity_b: str
    image_b: str

    @property
    def same(self):
        return self.identity_a == self.identity_b


class Thresholds(NamedTuple):
    same: float  # score >= same: "same"
    different: float  # score < different: "different"; in between: inconclusive


def _digest(*parts):
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()


def split_identities(identities, calibration_count, seed):
    """(calibration, evaluation): disjoint, sorted, independent of input order."""
    names = sorted(identities)
    if len(set(names)) != len(names):
        raise ValueError("duplicate identity")
    if not 0 < calibration_count < len(names):
        raise ValueError("both splits need at least one identity")
    ranked = sorted(names, key=lambda name: _digest(seed, "split", name))
    return sorted(ranked[:calibration_count]), sorted(ranked[calibration_count:])


def generate_pairs(images, genuine_per_identity, impostor_count, seed):
    """Seeded pairs from {identity: [image id, ...]}, genuine ones first.

    Call it once per split, so that no pair crosses the splits. An identity with
    too few images gives all the genuine pairs it has. No pair repeats.
    """
    images = {name: sorted(images[name]) for name in sorted(images)}
    for name, ids in images.items():
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"identity {name!r} has no images or repeated images")

    pairs = []
    for name, ids in images.items():
        ranked = sorted(
            itertools.combinations(ids, 2),
            key=lambda ab: _digest(seed, "genuine", name, *ab),
        )
        for a, b in sorted(ranked[:genuine_per_identity]):
            pairs.append(Pair(name, a, name, b))

    names = list(images)
    total = sum(map(len, images.values()))
    available = (total**2 - sum(len(ids) ** 2 for ids in images.values())) // 2
    if not 0 <= impostor_count <= available:
        raise ValueError(f"only {available} impostor pairs exist")
    if impostor_count * 4 >= available:  # dense: rank every candidate
        candidates = (
            Pair(x, a, y, b)
            for x, y in itertools.combinations(names, 2)
            for a in images[x]
            for b in images[y]
        )
        chosen = sorted(candidates, key=lambda p: _digest(seed, "impostor", *p))
        chosen = chosen[:impostor_count]
    else:  # sparse: draw identities uniformly, then one image of each
        rng = random.Random(int(_digest(seed, "impostor"), 16))
        chosen = set()
        while len(chosen) < impostor_count:
            x, y = sorted(rng.sample(names, 2))
            chosen.add(Pair(x, rng.choice(images[x]), y, rng.choice(images[y])))
    return pairs + sorted(chosen)


def _weighted(trials, weights):
    """[(score, same, weight)] with a positive weight and a finite score."""
    trials = list(trials)
    weights = [1] * len(trials) if weights is None else list(weights)
    if len(weights) != len(trials):
        raise ValueError("one weight per trial")
    rows = [(s, bool(same), w) for (s, same), w in zip(trials, weights) if w]
    if any(s is None or not math.isfinite(s) for s, _, _ in rows):
        raise ValueError("scores must be finite numbers")
    return rows


def _totals(rows):
    genuine = sum(w for _, same, w in rows if same)
    impostor = sum(w for _, same, w in rows if not same)
    if not genuine or not impostor:
        raise ValueError("need both genuine and impostor trials")
    return genuine, impostor


def rates(trials, threshold, weights=None):
    """FAR, TAR and FRR at one threshold."""
    rows = _weighted(trials, weights)
    genuine, impostor = _totals(rows)
    accepted = [(same, w) for s, same, w in rows if s >= threshold]
    tar = sum(w for same, w in accepted if same) / genuine
    far = sum(w for same, w in accepted if not same) / impostor
    return {"far": far, "tar": tar, "frr": 1 - tar}


def roc(trials, weights=None):
    """[(threshold, FAR, TAR)] from accept-nothing to accept-everything."""
    rows = _weighted(trials, weights)
    genuine, impostor = _totals(rows)
    rows.sort(key=lambda row: -row[0])
    points = [(math.inf, 0.0, 0.0)]
    accepted = {True: 0, False: 0}
    for score, group in itertools.groupby(rows, key=lambda row: row[0]):
        for _, same, w in group:
            accepted[same] += w
        points.append((score, accepted[False] / impostor, accepted[True] / genuine))
    return points


def tar_at_far(trials, target_far, weights=None):
    """Best TAR whose FAR does not exceed the target, with no interpolation.

    This picks its threshold on the data given. On the evaluation split it
    describes the curve; the decision results must use calibration thresholds.
    """
    return max(tar for _, far, tar in roc(trials, weights) if far <= target_far)


def eer(trials, weights=None):
    """Error rate where FAR = FRR, linear between neighbouring ROC points."""
    points = [(far, 1 - tar) for _, far, tar in roc(trials, weights)]
    for (far0, frr0), (far1, frr1) in zip(points, points[1:]):
        if far1 >= frr1:
            gap0, gap1 = far0 - frr0, far1 - frr1
            return far0 + (far1 - far0) * (-gap0 / (gap1 - gap0))
    raise AssertionError("a ROC always ends at FAR 1, FRR 0")


def _allowed_errors(target, count, kind):
    allowed = math.floor(target * count + 1e-9)
    if not 1 <= allowed < count:
        raise ValueError(f"{kind} target {target} cannot be resolved by {count} trials")
    return allowed


def threshold_for_far(trials, target_far):
    """Lowest threshold at which FAR <= target on these trials (ties are safe).

    Refuses a target that would allow less than one false accept.
    """
    scores = sorted((s for s, same, _ in _weighted(trials, None) if not same))[::-1]
    allowed = _allowed_errors(target_far, len(scores), "FAR")
    return math.nextafter(scores[allowed], math.inf)


def threshold_for_frr(trials, target_frr):
    """Highest threshold at which FRR <= target on these trials."""
    scores = sorted(s for s, same, _ in _weighted(trials, None) if same)
    return scores[_allowed_errors(target_frr, len(scores), "FRR")]


def calibrate(trials, target_far, target_frr):
    """Three-way thresholds. Use calibration trials only.

    If the two targets leave no gap, there is no inconclusive band and the FAR
    threshold decides alone; both targets still hold on the calibration trials.
    """
    same = threshold_for_far(trials, target_far)
    return Thresholds(same, min(same, threshold_for_frr(trials, target_frr)))


def decide(score, thresholds):
    """A missing score (no face found) is inconclusive, never "different"."""
    if score is None:
        return INCONCLUSIVE
    if score >= thresholds.same:
        return SAME
    return DIFFERENT if score < thresholds.different else INCONCLUSIVE


def decision_rates(trials, thresholds, weights=None):
    """Share of each decision among genuine and among impostor trials."""
    trials = list(trials)
    weights = [1] * len(trials) if weights is None else list(weights)
    if len(weights) != len(trials):
        raise ValueError("one weight per trial")
    counts = Counter()
    for (score, same), weight in zip(trials, weights):
        counts[bool(same), decide(score, thresholds)] += weight
    result = {}
    for group, same in (("genuine", True), ("impostor", False)):
        total = sum(counts[same, d] for d in (SAME, DIFFERENT, INCONCLUSIVE))
        if not total:
            raise ValueError("need both genuine and impostor trials")
        for decision in (SAME, DIFFERENT, INCONCLUSIVE):
            result[f"{group}_{decision}"] = counts[same, decision] / total
    return result


def _percentile(ordered, fraction):
    position = fraction * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_identities(
    scored, statistic, *, resamples=1000, seed=0, level=0.95
):
    """Percentile intervals from resampling identities, not pairs.

    scored: [(score, identity_a, identity_b)]. Identities are drawn with
    replacement; a genuine pair is then counted m(a) times and an impostor pair
    m(a)*m(b) times. statistic(trials, weights) returns {name: number}.
    Resamples on which it raises ValueError (a group is empty) are dropped; more
    than 5 % dropped is an error. Returns {name: (low, high)}.
    """
    scored = list(scored)
    names = sorted({name for _, a, b in scored for name in (a, b)})
    trials = [(score, a == b) for score, a, b in scored]
    rng = random.Random(int(_digest(seed, "bootstrap"), 16))
    values, used = {}, 0
    for _ in range(resamples):
        drawn = Counter(rng.choices(names, k=len(names)))
        weights = [drawn[a] if a == b else drawn[a] * drawn[b] for _, a, b in scored]
        try:
            result = statistic(trials, weights)
        except ValueError:
            continue
        used += 1
        for key, value in result.items():
            values.setdefault(key, []).append(value)
    if not used or used < 0.95 * resamples:
        raise ValueError(f"only {used} of {resamples} resamples were usable")
    tail = (1 - level) / 2
    return {
        key: (_percentile(sorted(v), tail), _percentile(sorted(v), 1 - tail))
        for key, v in values.items()
    }
