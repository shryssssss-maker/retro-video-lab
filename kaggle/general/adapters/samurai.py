"""SAMURAI (SAM 2.1 B+ with Kalman-filter mask selection and memory selection),
using the fork's shipped samurai config: first-frame mask, forward only, one
object per session. The fork is not installed; PYTHONPATH makes its `sam2` win
over the official package.

Differences from the fork's own scripts: a mask prompt instead of a box,
post-processing off (the scripts leave the builder's default on), frames from
the shared frame store (same PIL resize, mean and std as the fork's JPEG
loader), and one predictor reused with its per-sequence state reset instead of
a new one per video.

No workaround is applied to the tracking code. Read at the pinned commit: the
mask prompt takes the single-mask path, which leaves the Kalman filter alone
(it starts on frame 1, as after a box prompt); memory selection never reads the
scores of frames 0 and 1, so the prompt frame needs none; videos shorter than
stable_frames_threshold stay in the warm-up branch. During a long absence the
selection loop scans back to the last frames that passed, so it gets slower.
"""

from pathlib import Path

import os
import numpy as np

NAME = "SAMURAI"
REPO = ("yangchris11/samurai", "76ba195984892b0d1e3db5d9c9f90bb62175680a")
PYTHONPATH = "sam2"  # holds the fork's `sam2` package
PIP = ["loguru==0.7.3"]  # imported by the fork's sam2_base.py
CONFIGS = {"bplus": "configs/samurai/sam2.1_hiera_b+.yaml"}


def check_fork(repo):
    """The official package is installed too and must not be the one in use."""
    import sam2

    found = getattr(sam2, "__file__", None)  # None for a namespace package
    if found is None or not Path(found).resolve().is_relative_to(Path(repo).resolve()):
        raise RuntimeError(
            f"`import sam2` gave {found or list(sam2.__path__)}, not the SAMURAI "
            f"fork inside {repo}; put {Path(repo) / PYTHONPATH} first on PYTHONPATH"
        )


class Adapter:
    def __init__(self, repo, checkpoint, variant):
        # Importing sam2 points Hydra at that package's configs.
        check_fork(repo)

        import torch
        from sam2 import sam2_video_predictor
        from sam2.build_sam import build_sam2_video_predictor

        self.torch = torch
        self.module = sam2_video_predictor
        self.predictor = build_sam2_video_predictor(
            CONFIGS[variant],
            str(checkpoint),
            device="cuda",
            apply_postprocessing=False,
        )
        if not self.predictor.samurai_mode:
            raise RuntimeError("the model was built with samurai_mode off")

    def reset(self):
        """The fork keeps these on the model, not in the inference state."""
        model = self.predictor
        model.kf_mean = None
        model.kf_covariance = None
        model.stable_frames = 0
        model.frame_cnt = 0
        model.history = {}

    def track(self, video, mask):
        torch = self.torch
        store = video.store(self.predictor.image_size)

        def load_video_frames(video_path, image_size, **ignored):
            return store, video.height, video.width

        self.module.load_video_frames = load_video_frames
        self.reset()
        with torch.inference_mode(), torch.autocast(
                "cuda", dtype=getattr(torch, os.environ.get("PRECISION", "float16"))
            ):
            state = self.predictor.init_state(
                video_path="frame-store", offload_video_to_cpu=True
            )
            self.predictor.add_new_mask(
                state, frame_idx=0, obj_id=1, mask=np.asarray(mask, bool)
            )
            for index, _, logits in self.predictor.propagate_in_video(state):
                yield index, (logits[0, 0] > 0.0).cpu().numpy()


def create(repo, checkpoint, variant):
    return Adapter(repo, checkpoint, variant)
