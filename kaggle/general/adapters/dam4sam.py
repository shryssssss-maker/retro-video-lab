"""DAM4SAM, the authors' sam21pp-B tracker (dam4sam_tracker.DAM4SAMTracker),
initialised from the first-frame mask and run frame by frame as run_on_didi.py
does, under float16 autocast (their torch.cuda.amp.autocast default).

The authors' code does its own preprocessing, so the shared frame store is not
used. Differences from their scripts:
  - the checkpoint path is passed in instead of read from checkpoints/;
  - fill_hole_area is 0. Their fill_holes_in_mask_scores returns its input, so
    masks are the same, and the prebuilt sam2/_C.so in the repository is then
    never loaded;
  - vot-toolkit is replaced by the stand-in below;
  - frame 0 yields the tracker's own initialisation mask, not the given mask.
"""

import os
import sys
import os
import types
from enum import Enum
from pathlib import Path

import os
import numpy as np
from PIL import Image

NAME = "DAM4SAM"
REPO = ("jovanavidenovic/DAM4SAM", "aad389b85c224bd408da8923e8fcb96410cf7e30")
PYTHONPATH = ""
PIP = []  # cv2, tqdm and yaml are already in the Kaggle image
TRACKERS = {"bplus": "sam21pp-B"}


# Stand-in for the vot-toolkit 0.7.1 calls the tracker makes, following
# vot/region/shapes.py and vot/region/raster.py at tag v0.7.1.


class RegionType(Enum):
    SPECIAL = 0
    RECTANGLE = 1
    POLYGON = 2
    MASK = 3


class Rectangle:
    def __init__(self, x, y, width, height):
        self.x, self.y, self.width, self.height = x, y, width, height


class Mask:
    """A full-image mask at offset (0, 0)."""

    def __init__(self, mask):
        self.mask = (np.asarray(mask).astype(np.uint8) > 0).astype(np.uint8)

    def rasterize(self, bounds):
        """Crop or zero-pad to inclusive bounds (0, 0, right, bottom)."""
        left, top, right, bottom = bounds
        if left != 0 or top != 0:
            raise NotImplementedError("only bounds starting at (0, 0)")
        out = np.zeros((bottom + 1, right + 1), np.uint8)
        part = self.mask[: bottom + 1, : right + 1]
        out[: part.shape[0], : part.shape[1]] = part
        return out

    def convert(self, rtype):
        if rtype is not RegionType.RECTANGLE:
            raise NotImplementedError(rtype)
        rows = np.flatnonzero(self.mask.any(axis=1))
        if not len(rows):
            return Rectangle(0, 0, 0, 0)
        columns = np.flatnonzero(self.mask.any(axis=0))
        left, top = int(columns[0]), int(rows[0])
        # As the toolkit: width and height are last minus first, without + 1.
        return Rectangle(left, top, int(columns[-1]) - left, int(rows[-1]) - top)


def overlap(a, b):
    """IoU of two rectangles, each covering pixels x .. x + width - 1."""
    a_right, a_bottom = a.x + a.width - 1, a.y + a.height - 1
    b_right, b_bottom = b.x + b.width - 1, b.y + b.height - 1
    # The toolkit calls a joint extent under two pixels wide or high identical.
    if min(a.x, b.x) >= max(a_right, b_right):
        return 1.0
    if min(a.y, b.y) >= max(a_bottom, b_bottom):
        return 1.0
    width = max(0, min(a_right, b_right) - max(a.x, b.x) + 1)
    height = max(0, min(a_bottom, b_bottom) - max(a.y, b.y) + 1)
    shared = width * height
    total = a.width * a.height + b.width * b.height - shared
    return shared / total if total > 0 else 0.0


def calculate_overlaps(first, second):
    if len(first) != len(second):
        raise ValueError("lists not of the same size")
    return [overlap(a, b) for a, b in zip(first, second)]


def install_vot_stand_in():
    contents = {
        "vot": {},
        "vot.region": {"RegionType": RegionType},
        "vot.region.raster": {"calculate_overlaps": calculate_overlaps},
        "vot.region.shapes": {"Mask": Mask},
    }
    for name, values in contents.items():
        module = types.ModuleType(name)
        module.__path__ = []
        module.__dict__.update(values)
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)


def import_tracker(repo):
    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    install_vot_stand_in()
    # The repository's utils/ has no __init__.py, so any installed package
    # called "utils" would win over it. Bind the name to the folder.
    utils = types.ModuleType("utils")
    utils.__path__ = [str(repo / "utils")]
    sys.modules["utils"] = utils

    import sam2

    if repo not in Path(sam2.__file__).resolve().parents:
        raise RuntimeError(
            f"sam2 was imported from {sam2.__file__}, not from DAM4SAM at {repo}; "
            "the repository root must come first on PYTHONPATH"
        )
    import dam4sam_tracker

    return dam4sam_tracker


class Adapter:
    uses_store = False

    def __init__(self, repo, checkpoint, variant):
        import torch

        module = import_tracker(repo)
        name = TRACKERS[variant]
        config = module.determine_tracker(name)[1]
        module.determine_tracker = lambda _: (str(checkpoint), config)
        self.torch = torch
        self.tracker = module.DAM4SAMTracker(name)
        self.tracker.predictor.fill_hole_area = 0

    def track(self, video, mask):
        torch, tracker = self.torch, self.tracker

        def run(step, index, *arguments):
            image = Image.fromarray(video.rgb(index))
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=getattr(torch, os.environ.get("PRECISION", "float16"))
            ):
                return step(image, *arguments)["pred_mask"] > 0

        try:
            # initialize() builds a new state and clears the per-object history.
            yield 0, run(tracker.initialize, 0, np.asarray(mask, bool))
            for index in range(1, len(video)):
                yield index, run(tracker.track, index)
        finally:
            # Release this object's memory bank before the next one.
            tracker.inference_state = None
            tracker.predictor.curr_out = None


def create(repo, checkpoint, variant):
    return Adapter(repo, checkpoint, variant)
