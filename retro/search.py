"""Photo search: decide which library face a reference portrait matches.

Standard library only. Face detection and embedding are plugged in from outside
(see scripts/photo_search.py), so either can be replaced. The decision uses
only the reference image's embedding and the faces found in the video: no
track IDs, asset IDs or ground truth.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Face:
    """One detected face: frame index, [x, y, w, h], and a unit embedding."""

    frame: int
    box: tuple
    score: float
    embedding: tuple


@dataclass(frozen=True)
class Decision:
    outcome: str  # "matched" or "inconclusive"
    reason: str
    similarity: float | None = None
    frame: int | None = None
    box: tuple | None = None
    support: int = 0


def unit(vector):
    vector = tuple(vector)  # it is read twice, and may be a generator
    length = math.sqrt(sum(v * v for v in vector))
    if not length:
        raise ValueError("empty embedding")
    return tuple(v / length for v in vector)


def similarity(a, b):
    if not a or len(a) != len(b):
        raise ValueError("embeddings are empty or differ in size")
    return sum(x * y for x, y in zip(a, b))


def body_box(face_box, width, height):
    """A body box guessed from a face box, clipped to the picture.

    This is the automatic face-to-body link: geometry only, with no knowledge of
    which body mask belongs to whom. It assumes an upright person.
    """
    x, y, w, h = face_box
    centre = x + w / 2
    left, right = centre - 1.6 * w, centre + 1.6 * w
    top, bottom = y - 0.25 * h, y + 7.0 * h
    left, top = max(0.0, left), max(0.0, top)
    right, bottom = min(float(width), right), min(float(height), bottom)
    return [
        round(left),
        round(top),
        max(1, round(right - left)),
        max(1, round(bottom - top)),
    ]


def body_points(face_box, height):
    """A point on the face and one on the chest, to go with body_box.

    Box plus these two points was chosen on calibration characters
    (scripts/association_test.py).
    """
    x, y, w, h = face_box
    centre = x + w / 2
    return [[centre, y + h / 2], [centre, min(height - 1, y + 2.0 * h)]]


def overlaps(a, b):
    """Intersection over union of two [x, y, w, h] boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    wide = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    high = max(0, min(ay + ah, by + bh) - max(ay, by))
    shared = wide * high
    union = aw * ah + bw * bh - shared
    return shared / union if union else 0.0


def chains(faces, max_gap=10, min_overlap=0.3):
    """Group faces that move continuously, so one lucky frame cannot decide.

    A face joins the chain whose latest face overlaps it most, within `max_gap`
    frames. Two faces of one frame never join the same chain.
    """
    out = []
    for face in sorted(faces, key=lambda f: (f.frame, -f.score)):
        best, found = min_overlap, None
        for chain in out:
            last = chain[-1]
            if 0 < face.frame - last.frame <= max_gap:
                value = overlaps(face.box, last.box)
                if value >= best:
                    best, found = value, chain
        if found is None:
            out.append([face])
        else:
            found.append(face)
    return out


def verify(
    visible, evidence, accept, match_frame, window=20, stretch_gate=None, anchor_floor=None
):
    """Which tracked frames still show the matched person?

    visible: frames that have a mask. evidence: {frame: best similarity of a
    face lying inside the mask there}. A tracker can drift onto someone else, so
    within each unbroken stretch a frame is kept if a matching face is within
    `window` frames; dropped if only non-matching faces are; and with no face
    nearby it takes the verdict of the nearest face in the stretch. A stretch
    with no face at all is kept only if it contains the match itself.

    stretch_gate: if given, a stretch that does not contain the match is also
    dropped unless the median similarity of its faces reaches this value, so a
    few chance hits on a wrong person cannot keep a whole stretch.

    anchor_floor: if given, the stretch that contains the match uses this lower
    bar instead of `accept`. The tracker followed that person continuously from
    the match, so a turned head (low similarity) is not evidence of someone else;
    only a clearly different face (below the floor) cuts the stretch.
    """
    stretches = []
    for frame in sorted(visible):
        if stretches and frame == stretches[-1][-1] + 1:
            stretches[-1].append(frame)
        else:
            stretches.append([frame])
    kept = set()
    for stretch in stretches:
        seen = [f for f in stretch if f in evidence]
        if not seen:
            if match_frame in stretch:
                kept.update(stretch)
            continue
        if stretch_gate is not None and match_frame not in stretch:
            values = sorted(evidence[f] for f in seen)
            if values[len(values) // 2] < stretch_gate:
                continue
        bar = accept
        if anchor_floor is not None and match_frame in stretch:
            bar = anchor_floor
        for frame in stretch:
            near = [f for f in seen if abs(f - frame) <= window]
            near = near or [min(seen, key=lambda f: abs(f - frame))]
            if any(evidence[f] >= bar for f in near):
                kept.add(frame)
    return kept


def search(reference, faces, accept, margin=0.05, top=3, min_support=2):
    """Match a reference embedding against the faces found in a video.

    A chain's similarity is the mean of its `top` best faces. The best chain is
    accepted only if it reaches `accept`, has at least `min_support` faces, and
    beats every chain seen at the same time by `margin`; otherwise the result is
    inconclusive.
    """
    if reference is None:
        return Decision("inconclusive", "no usable face in the reference image")
    scored = []
    for chain in chains(faces):
        values = sorted(
            ((similarity(reference, f.embedding), f) for f in chain),
            key=lambda item: -item[0],
        )
        best = values[:top]
        scored.append((sum(v for v, _ in best) / len(best), chain, best[0][1]))
    scored = [s for s in scored if len(s[1]) >= min_support]
    if not scored:
        return Decision("inconclusive", "no face seen often enough in the video")
    scored.sort(key=lambda item: -item[0])
    value, chain, face = scored[0]
    if value < accept:
        return Decision("inconclusive", "no face is similar enough", round(value, 4))
    frames = {f.frame for f in chain}
    rivals = [v for v, other, _ in scored[1:] if frames & {f.frame for f in other}]
    if rivals and value - max(rivals) < margin:
        return Decision(
            "inconclusive", "two different faces match about equally", round(value, 4)
        )
    return Decision(
        "matched",
        "face similarity above the calibrated threshold",
        round(value, 4),
        face.frame,
        tuple(face.box),
        len(chain),
    )
