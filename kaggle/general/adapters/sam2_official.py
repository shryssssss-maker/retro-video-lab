"""Official SAM 2.1, one object per session, as tools/vos_inference.py does with
--per_obj_png_file: first-frame mask, forward only, post-processing off.
The differences from that script: frames come from the shared frame store
(same preprocessing values) and autocast is float16 for the T4, not bfloat16.
"""

import os

import numpy as np

NAME = "SAM 2.1"
REPO = None  # the pinned package installed by run.py
PIP = []
CONFIGS = {
    "bplus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}


class Adapter:
    def __init__(self, checkpoint, variant):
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

    def track(self, video, mask):
        torch = self.torch
        store = video.store(self.predictor.image_size)

        def load_video_frames(video_path, image_size, **ignored):
            return store, video.height, video.width

        self.module.load_video_frames = load_video_frames
        # Meta's own scripts use bfloat16; a T4 needs float16.
        precision = getattr(torch, os.environ.get("PRECISION", "float16"))
        with torch.inference_mode(), torch.autocast("cuda", dtype=precision):
            state = self.predictor.init_state(
                video_path="frame-store", offload_video_to_cpu=True
            )
            self.predictor.add_new_mask(
                state, frame_idx=0, obj_id=1, mask=np.asarray(mask, bool)
            )
            for index, _, logits in self.predictor.propagate_in_video(state):
                yield index, (logits[0, 0] > 0.0).cpu().numpy()


def create(repo, checkpoint, variant):
    return Adapter(checkpoint, variant)
