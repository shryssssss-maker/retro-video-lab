# Research log (checked 8 December 2026)

These are what sources state. None is a project result.

| Source | What it supports | Limits |
|---|---|---|
| [SAM 2 repository](https://github.com/facebookresearch/sam2) | Needs Python ≥3.10, torch ≥2.5.1; Apache 2.0; CUDA extension optional (`SAM2_BUILD_CUDA=0`); video prompts attach to frames; `reverse=True` propagation; loader accepts MP4 or a folder of integer-named JPEGs and loads all frames; authors report SA-V test J&F 78.2 for 2.1 Base Plus | Compatibility with Python 3.13 untested. Speed figures are on an A100 |
| [Hugging Face SAM 2 video](https://huggingface.co/docs/transformers/model_doc/sam2_video) | Documents streaming inference | Page partly read; not tested |
| [MOTSynth, MOTChallenge](https://motchallenge.net/data/MOTSynth-MOT-CVPR22/) | 764 sequences, 1800 frames, 20 fps, 1080p; static and moving cameras; CC BY-NC-SA 3.0 | No Rockstar/GTA V statement found; page partly read |
| [InsightFace](https://github.com/deepinsight/insightface) | Code MIT; pretrained models non-commercial research only | Per-checkpoint terms not read |
| [PersonPath22](https://amazon-science.github.io/tracking-dataset/personpath22.html) | CC BY-NC 4.0; asks users not to identify people or generate biometric information | |
| [NIST FIVE 2024](https://pages.nist.gov/frvt/html/frte_five.html) | Evaluates software submitted through NIST's interface | Page fetched only as a title; from search snippets. Current status unverified |
| [NIST FRTE 1:1](https://pages.nist.gov/frvt/html/frvt11.html) | Reference for verification error definitions | Page content not retrieved on this date |
| [SAM2Long](https://arxiv.org/abs/2410.16268) | Abstract: average +3.0 points over 24 comparisons | Not reproduced |
| arXiv [2611.38601](https://arxiv.org/abs/2611.38601), [2611.37694](https://arxiv.org/abs/2611.37694), [2612.01644](https://arxiv.org/abs/2612.01644), [2606.24449](https://arxiv.org/abs/2606.24449) | Exist with matching titles (two have longer subtitles) | Abstracts only |
| [2612.01656](https://arxiv.org/abs/2612.01656) | Exists; actual title is "Tracking over a Thousand Objects with Frozen SAM" | Spec section 27.2 lists it under a description |

## Calculation, not a measurement

1800 frames × 3 × 1024 × 1024 × 4 bytes ≈ 21 GiB for the standard loader on one clip. Assumes a 1024 input size (the model config was not read). Measure in Phase 3.
