# Phase 3 results: SAM 2.1 Base Plus on the development sequences (9 December 2026)

**What this is:** manually prompted segmentation of synthetic characters. A box taken from the ground truth of one frame stands in for an operator's mark. **It is not automatic person-search accuracy.** CR-01, CR-02 and CR-03 remain unmet.

**What it covers:** 6 targets in 2 development clips (051, 144). No validation or test sequence was fetched, run or scored. 6 targets are too few to generalise from.

## Scores (protocol 1.1)

All 1800 frames of all 6 targets ran (coverage 1.0).

| All 6 targets, whole clip | IoU ≥ 0.5 | IoU ≥ 0.75 |
|---|---:|---:|
| Precision (micro) | 0.189 | 0.122 |
| Recall (micro) | 0.299 | 0.192 |
| F1 (micro) | 0.231 | 0.149 |
| F1 (macro, mean over targets) | 0.327 | 0.171 |
| Wrong-subject rate | 0.560 | 0.383 |

Mean IoU on visible frames: 0.257. At 0.5: before `k` precision 0.208, recall 0.349, F1 0.261; after `k` 0.169, 0.254, 0.203. Counts at 0.5: TP 477, FP 2,049, FN 1,118, TN 7,519, wrong-subject 1,414; 10,707 scored frames, 87 ignored.

### Per target (IoU ≥ 0.5)

| Clip, target | `k` | Box visibility at `k` | Visible frames | Precision | Recall | F1 | Wrong-subject frames |
|---|---:|---:|---:|---:|---:|---:|---:|
| 051, 2009 | 51 | 0.95 | 156 | 0.896 | 0.769 | 0.828 | 0 |
| 144, 2036 | 166 | 0.77 | 285 | 0.922 | 0.621 | 0.742 | 2 |
| 144, 2026 | 704 | 0.91 | 256 | 0.141 | 0.508 | 0.221 | 656 |
| 051, 2007 | 180 | 0.14 | 296 | 0.165 | 0.105 | 0.128 | 139 |
| 144, 2056 | 1199 | 0.32 | 228 | 0.021 | 0.066 | 0.032 | 527 |
| 051, 2024 | 360 | 0.05 | 374 | 0.010 | 0.011 | 0.011 | 90 |

### Appearance runs

| Measure | Paired | True runs unpaired | Predicted runs unpaired | Median absolute start / end error |
|---|---:|---:|---:|---|
| Correct runs | 20 of 87 | 67 | 5 | 0.025 s / 0.05 s |
| Reported runs | 18 of 87 | 69 | 104 | 0.0 s / 0.1 s |

Boundary errors are small only for the appearances that were found; most were not.

## What the stills show

- The three targets that were mostly hidden in the prompt frame failed. The two best targets were clearly visible there. With 6 targets this is an observation, not an established cause.
- After the target leaves, the model often takes up a different person and keeps following them (144, 2026 is the clearest case).
- It often does not pick a target up again after a long absence.
- Some counted false positives look like the known gap in the ground truth at the picture border (144, 2036: the target is partly visible at the edge with no annotation). They were not counted separately and the scores are unchanged.

No threshold, prompt or setting was tuned after seeing these results.

## Run record

| Item | Value |
|---|---|
| Code | `facebookresearch/sam2` `2b90b9f5ceec907a1c18123530e92e794ad901a4`; this repository `a3bb26797659773f15d44a0d76fb85c80448ef42` |
| Weights | `sam2.1_hiera_base_plus.pt`, 323,606,802 bytes, SHA-256 `a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5`, unmodified |
| Machine | Kaggle, 2 × Tesla T4 (15,360 MiB), 4 CPUs, 31.3 GiB RAM, Python 3.13.16 |
| Libraries | PyTorch 2.11.0+cu130 and torchvision 0.26.0+cu130 (as installed by Kaggle, unchanged); NumPy 2.1.3; Pillow 13.0.0; added: PyAV 19.0.2, hydra-core 1.3.2, iopath 0.1.10 |
| SAM 2 CUDA extension | Built, so the official post-processing was active |
| Precision | `float16` autocast. On 151 check frames against `float32`: mean IoU 0.9986, lowest 0.927, same visibility on every frame; no non-finite scores |
| Notebook | `retro-video-lab-phase3`, private. The earlier notebook still matches its preserved snapshot (SHA-256 `C4117917…`) |

### Frame loader check

On synthetic fixtures the frame store and SAM 2's own JPEG loader gave identical values (largest difference 0.0), for JPEG files and for decoded video. This ran before tracking in every run. The pixels themselves come from PyAV decoding; SAM 2's own MP4 path uses a different decoder, and its JPEG route adds a lossy step, so outputs are not claimed to be bit-identical to either.

### Time and memory (full run)

| Item | Value |
|---|---|
| Run time inside the notebook | 1,310 s (limit 1,430 s) |
| Install: dependencies / SAM 2 build / loader check | 13.9 / 107.1 / 9.6 s |
| Frame decoding per clip (during the install) | 148 and 156 s |
| Model load per GPU | 3.4–3.6 s |
| Seconds per frame | 0.202–0.211 (about 4.8 frames per second per GPU) |
| Time per 1800-frame target | 366–379 s |
| Peak GPU memory per worker | 2.21 GB allocated, 2.43 GB reserved (2,453 MiB seen by `nvidia-smi`) |
| Peak RAM per worker process | 7.5 GB, of which 5.66 GB is the frame store |
| Peak system RAM used | 15.7 GB |

These are for one object on 90-second 1080p clips. They say nothing about hour-long video.

### Downloads and storage

| Item | Bytes |
|---|---:|
| On Kaggle, full run: weights | 323,606,802 |
| On Kaggle, full run: videos 051 and 144 (identical to the laptop copies) | 285,738,966 |
| On Kaggle, full run: SAM 2 source | 55,645,345 |
| On Kaggle, full run: all network traffic received | 706,923,919 |
| Kaggle disk used / outputs kept | 848,011,264 / 4,097,076 |
| Laptop: results downloaded (both runs) | about 4.3 MB |

Each of the three completed runs downloaded the weights, source and video again; nothing was cached between them. No PyTorch or model weights were installed or stored on the laptop.

### GPU quota

| Run | Hours |
|---|---:|
| Check run | 0.08 |
| Second check run, started by mistake | 0.08 |
| Full run | 0.37 |
| **Phase 3 total** | **0.53** |

A first submission of the full run stayed queued for about an hour, used no quota, and was cancelled by the owner and resubmitted.

## Deviations from the approved plan

| Deviation | Reason or effect |
|---|---|
| 0.53 GPU hours instead of at most 0.5; full run limit 24 minutes instead of 20 | The mistaken second check run. The owner approved about 0.57 hours |
| The second check run | A rejected file edit did not stop the push sent with it |
| Both of the session's T4s used, one target per GPU at a time | Needed to finish 6 targets; inference per target is unchanged |
| CUDA extension built, where the plan said off | Keeps the official inference behaviour |
| Between check and full run: faster frame lookup and mask encoding, decoding during the install | Same values; covered by tests and the loader check |

## Reproducibility

Prediction files are kept locally (`artifacts/phase3/full/`, not in the repository). SHA-256:

| File | SHA-256 |
|---|---|
| 051_2007.jsonl | `95cd1092bd90cd1bee6cdd7391fcf2b7f4f3c12666d1759feb27f828f5542109` |
| 051_2009.jsonl | `50fb5962002a5240365a17346a820122746728605e53282dd5b6c253e175a7ee` |
| 051_2024.jsonl | `27c3578ce9827adb7aea59846800e30a2a3f194c21be2773bb1e714455cac29d` |
| 144_2026.jsonl | `f1e75845928b0ad279987ded305eb552a75d3602689a10a9b9cb5ad542f65bad` |
| 144_2036.jsonl | `2602dc17936aa2f86f57647078c442f6ccb809d925e3413cafa2ed4a78c77315` |
| 144_2056.jsonl | `19273ce3370ac41ba66b107569232423583042e0aafbe0a640afed8b4775e22f` |

```
python scripts/evaluate.py --split development FILE...
python scripts/overlay_predictions.py FILE...
python scripts/make_demo.py artifacts/phase3/full/phase3
```

The run was done once. Repeatability between runs was not tested.

## Not verified

- The owner has not yet looked at the stills or the demo.
- Any validation or test sequence.
- Why individual targets failed.
