"""Photo-search decisions on hand-made embeddings."""

import pytest

from retro import search

ALICE, BOB = search.unit((1, 0, 0)), search.unit((0, 1, 0))


def face(frame, x, embedding, score=0.9):
    return search.Face(frame, (x, 10, 20, 20), score, search.unit(embedding))


def two_people():
    return [face(f, 10 + f, (1, 0.1, 0)) for f in range(5)] + [
        face(f, 200 + f, (0.1, 1, 0)) for f in range(5)
    ]


def test_unit_accepts_a_generator_and_bad_embeddings_are_refused():
    assert search.unit(float(v) for v in (3, 4)) == (0.6, 0.8)
    with pytest.raises(ValueError):
        search.similarity((), ())


def test_the_reference_decides_who_is_chosen():
    faces = two_people()
    first = search.search(ALICE, faces, accept=0.5)
    second = search.search(BOB, faces, accept=0.5)
    assert (first.outcome, second.outcome) == ("matched", "matched")
    assert first.box[0] < 100 < second.box[0]
    assert first.support == 5


def test_unknown_person_is_inconclusive():
    result = search.search(search.unit((0, 0, 1)), two_people(), accept=0.5)
    assert result.outcome == "inconclusive" and result.frame is None


def test_two_equal_candidates_at_once_are_inconclusive():
    twins = [face(f, 10, (1, 0, 0)) for f in range(4)] + [
        face(f, 200, (1, 0.01, 0)) for f in range(4)
    ]
    result = search.search(ALICE, twins, accept=0.5)
    assert result.reason.startswith("two different faces")


def test_a_single_flicker_or_missing_reference_is_inconclusive():
    assert search.search(ALICE, [face(3, 10, (1, 0, 0))], 0.5).outcome == "inconclusive"
    assert search.search(None, two_people(), 0.5).outcome == "inconclusive"


def test_verify_drops_the_stretch_where_another_face_appears():
    visible = range(0, 100)
    evidence = {5: 0.8, 10: 0.7, 70: 0.1, 90: 0.05}
    kept = search.verify(visible, evidence, accept=0.35, match_frame=5)
    assert {0, 5, 30} <= kept
    assert not {70, 90, 99} & kept


def test_stretch_gate_drops_a_stretch_kept_by_a_chance_hit():
    visible = [*range(0, 40), *range(100, 140)]
    # the second stretch has one lucky 0.4 among faces that do not match
    evidence = {5: 0.8, 110: 0.4, 115: 0.2, 120: 0.25, 125: 0.2, 130: 0.3}
    plain = search.verify(visible, evidence, 0.35, match_frame=5)
    gated = search.verify(visible, evidence, 0.35, match_frame=5, stretch_gate=0.35)
    assert 110 in plain
    assert not set(range(100, 140)) & gated
    assert set(range(0, 40)) <= gated


def test_anchor_floor_keeps_the_match_stretch_when_the_head_turns():
    visible = range(0, 200)
    # a clear face at the match, then weak profile faces as the person turns away
    evidence = {5: 0.8, 60: 0.27, 80: 0.25, 150: 0.05}
    plain = search.verify(visible, evidence, 0.35, match_frame=5)
    floor = search.verify(visible, evidence, 0.35, match_frame=5, anchor_floor=0.2)
    assert 70 not in plain
    assert 70 in floor and 90 in floor
    assert 190 not in floor  # a clearly different face still cuts it


def test_verify_keeps_only_the_match_stretch_without_faces():
    visible = [*range(0, 10), *range(50, 60)]
    assert search.verify(visible, {}, 0.35, match_frame=3) == set(range(10))


def test_chains_follow_motion_and_split_distant_faces():
    groups = search.chains(two_people())
    assert sorted(len(g) for g in groups) == [5, 5]
    late = [face(0, 10, (1, 0, 0)), face(40, 10, (1, 0, 0))]
    assert len(search.chains(late)) == 2


def test_body_box_is_below_the_face_and_clipped():
    assert search.body_box((100, 100, 20, 20), 1920, 1080) == [78, 95, 64, 145]
    x, y, w, h = search.body_box((0, 1040, 40, 40), 1920, 1080)
    assert x == 0 and y + h == 1080
