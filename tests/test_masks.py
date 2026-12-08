"""The run-length code, compared with pycocotools as an independent implementation."""

import random

import numpy as np
import pytest
from pycocotools import mask as coco

from retro import masks

HEIGHT, WIDTH = 37, 53


def random_mask(seed):
    generator = random.Random(seed)
    array = np.zeros((HEIGHT, WIDTH), np.uint8)
    for _ in range(generator.randint(0, 6)):
        x, y = generator.randrange(WIDTH), generator.randrange(HEIGHT)
        array[y : y + generator.randint(1, 20), x : x + generator.randint(1, 20)] = 1
    return np.asfortranarray(array)


def runs_of(array):
    flat = np.concatenate(([0], array.ravel(order="F"), [0]))
    edges = np.flatnonzero(np.diff(flat))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


@pytest.mark.parametrize("seed", range(40))
def test_encoding_matches_pycocotools(seed):
    array = random_mask(seed)
    theirs = coco.encode(array)["counts"].decode()
    runs = runs_of(array)
    assert masks.encode(runs, HEIGHT, WIDTH) == theirs
    assert masks.decode(theirs, HEIGHT, WIDTH) == runs
    assert masks.area(runs) == int(array.sum())


@pytest.mark.parametrize("seed", range(40))
def test_overlap_and_box_match_pixel_counts(seed):
    a, b = random_mask(seed), random_mask(seed + 1000)
    assert masks.intersection(runs_of(a), runs_of(b)) == int((a & b).sum())
    if a.any():
        expected = [int(v) for v in coco.toBbox(coco.encode(a))]
        assert masks.bounding_box(runs_of(a), HEIGHT) == expected


@pytest.mark.parametrize("bad", ["", "0", "\x00\x00", None])
def test_bad_or_wrong_sized_strings_are_rejected(bad):
    with pytest.raises(ValueError):
        masks.decode(bad, HEIGHT, WIDTH)
