"""SAM2Long (SAM 2.1 with a memory tree), one object per session, as the fork's
tools/vos_inference.py does: first-frame mask, forward only, post-processing off.

Hyperparameters are those of the SAM 2.1 evaluation commands in the fork's
tools/README.md: num_pathway=3, iou_thre=0.1, uncertainty=2. The paper
(arXiv 2410.16268v3, section 4.1) reports iou_thre=0.3 with the same other two
values, and the script's argparse defaults are 0.3 and 1. We follow the
published SAM 2.1 commands; nothing is tuned here.

Differences from the authors' run:
- frames come from the shared frame store (same preprocessing values);
- autocast is float16 for the T4, not bfloat16 (stored spatial memory is still
  cast to bfloat16 by the fork and promoted to float32 when concatenated);
- video frames and tracking state are offloaded to CPU memory;
- all attention kernels are allowed (see below);
- full-resolution masks are made one at a time instead of all on the GPU.

propagate_in_video in this fork is not a generator: it tracks the whole video,
then returns (obj_ids, masks), masks[i] belonging to frame start_frame_idx + i
and taken from the best pathway. So nothing is yielded until tracking is done.
"""

import os
import sys
from pathlib import Path

import os
import numpy as np

NAME = "SAM2Long"
REPO = ("Mark12Ding/SAM2Long", "d70b50a7936fec55af201244ecde3d4433aff943")
PYTHONPATH = ""  # the fork's sam2 package is at the repository root
PIP = []
CONFIGS = {
    "bplus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}
NUM_PATHWAY = 3
IOU_THRE = 0.1
UNCERTAINTY = 2


def import_fork(repo):
    """Import sam2 from the fork, never the official package in site-packages."""
    root = Path(repo).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import sam2  # also points Hydra at this package's configs

    if not Path(sam2.__file__).resolve().is_relative_to(root):
        raise RuntimeError(
            f"sam2 was imported from {sam2.__file__}, not from the SAM2Long "
            f"repository {root}; put the repository first on PYTHONPATH"
        )


class Adapter:
    def __init__(self, repo, checkpoint, variant):
        import_fork(repo)
        import torch
        from sam2 import sam2_video_predictor
        from sam2.build_sam import build_sam2_video_predictor
        from sam2.modeling.sam import transformer

        # Below compute capability 8 (the T4 is 7.5) the fork's
        # sdp_kernel_context turns off both the flash and the memory-efficient
        # kernels, leaving only the math kernel. This flag, read on every call,
        # lets PyTorch choose instead.
        transformer.ALLOW_ALL_KERNELS = True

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
        predictor = self.predictor
        store = video.store(predictor.image_size)

        def load_video_frames(video_path, image_size, **ignored):
            return store, video.height, video.width

        self.module.load_video_frames = load_video_frames
        with torch.inference_mode(), torch.autocast(
                "cuda", dtype=getattr(torch, os.environ.get("PRECISION", "float16"))
            ):
            state = predictor.init_state(
                video_path="frame-store",
                offload_video_to_cpu=True,
                offload_state_to_cpu=True,
            )
            # Read by add_new_mask already, so they must be set before it.
            state["num_pathway"] = NUM_PATHWAY
            state["iou_thre"] = IOU_THRE
            state["uncertainty"] = UNCERTAINTY
            predictor.add_new_mask(
                state, frame_idx=0, obj_id=1, mask=np.asarray(mask, bool)
            )

            # propagate_in_video ends by resizing every frame's mask to video
            # size on the GPU and keeping them all in a list (about 3.3 GB for
            # 900 frames at 720p, 7.5 GB at 1080p). For that call only, make the
            # resize return its input, the 256x256 logits on the CPU; the
            # original resize is then applied frame by frame below.
            resize = predictor._get_orig_video_res_output
            predictor._get_orig_video_res_output = lambda _, masks: (masks, masks)
            try:
                _, low_res = predictor.propagate_in_video(state, start_frame_idx=0)
            finally:
                del predictor._get_orig_video_res_output

            if len(low_res) != len(video):
                raise RuntimeError(f"{len(low_res)} masks for {len(video)} frames")
            del state
            for index, logits in enumerate(low_res):
                _, full = resize(
                    {
                        "device": predictor.device,
                        "video_height": video.height,
                        "video_width": video.width,
                    },
                    logits,
                )
                yield index, (full[0, 0] > 0.0).cpu().numpy()


def create(repo, checkpoint, variant):
    return Adapter(repo, checkpoint, variant)
