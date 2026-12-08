# Phase ledger

Statuses: `not_started`, `awaiting_approval`, `in_progress`, `blocked`, `passed`.

| Phase | Status | Evidence |
|---|---|---|
| 0 Environment, data access, scope | `passed` (8 December 2026) | `environment.md`, `data-provenance.md`, `requirements.md`, `evaluation-protocol.md` 0.2 |
| 1 Data protocol and splits | `passed` (8 December 2026) | `evaluation-protocol.md` 1.0, `manifests/segmentation-v1.json`, `data-provenance.md` |
| 2 Media and evaluator | `passed` (9 December 2026) | `phase-2-results.md`, `evaluation-protocol.md` 1.1 |
| 3 SAM 2.1 Base Plus test | `awaiting_approval`: run and scored, stills need the owner's eyes | `phase-3-results.md` |
| 4 Retrospective workflow and demonstration | `blocked`: paused by the owner on 9 December | Plan below |
| Model improvement round | `awaiting_approval` | `experiment-plan.md` |
| 5–10 | `not_started` | |

## Blockers

| Blocker | Blocks |
|---|---|
| CR-01 to CR-03 unmet; professor not asked whether a partial deliverable is acceptable | Any claim of completing the assignment |
| Deadline: 10 December 2026, 4 PM (owner's local time). What must be handed in is not yet confirmed | Scope of the remaining work |
| Training requirement unknown | Phase 7 |

## Open technical risks

- Development accuracy is low: the model often follows a different person after the target leaves (`phase-3-results.md`).
- Ground truth can miss a subject at the picture border; several prompt frames show a mostly hidden subject (`phase-2-results.md`).
- Selected sequences lean toward less crowded scenes (see `evaluation-protocol.md`).

## Phase 1 result

| Split | Sequences | Targets |
|---|---|---:|
| Development | 051, 144 | 6 |
| Validation | 398, 518, 267, 728 | 12 |
| Test | 733, 151, 497, 077 | 12 |

- All 10 pass the annotation checks. 14 other candidates were rejected.
- Two runs gave a byte-identical manifest; 051 again gives 20 eligible tracks of 61.
- Annotation transfer was about 222 MB compressed (414 MB unpacked), against an estimate of about 70 MB. No video, install or GPU run.

## Phase 4 plan (proposed 9 December 2026, not yet approved)

**Objective:** by the deadline, one runnable demonstration of the supported workflow with an honest report. No new model, download or training.

1. **One command** that takes a development video, a frame and a box drawn by hand, and produces the prediction file, an annotated clip and a list of earlier and later appearance times. The model step runs on Kaggle; the rest on the laptop.
2. **An invalid-input case** (box outside the picture, frame out of range) that fails with a clear message.
3. **A short report** of what is met and unmet, the Phase 3 figures and the failure cases, for the professor.

| Resource | Amount |
|---|---|
| GPU | None, if the Phase 3 predictions are used for the demonstration. A live run from a new box needs about 0.15 h and separate approval |
| Downloads | None |

**Done when:** the command runs on a stored prediction, the clip plays, and the report states CR-01 to CR-03 as unmet.

**Not in this plan:** the portrait query, face recognition and identity linking. A prototype of those needs a separate decision, including a change to the rule that keeps face matching apart from tracking.

## Phase 3 plan (approved 9 December 2026; outcome and deviations in `phase-3-results.md`)

**Objective:** run SAM 2.1 Base Plus on the 6 development targets on one Kaggle T4, and measure scores, speed and memory. These are development numbers for a manually prompted component, not results for the assignment.

### Pinned

| Item | Value |
|---|---|
| Code | `facebookresearch/sam2` at `2b90b9f5ceec907a1c18123530e92e794ad901a4` (Apache 2.0) |
| Checkpoint | `sam2.1_hiera_base_plus.pt`, 323,606,802 bytes, from Meta's server; SHA-256 recorded at first fetch |
| Config | `sam2.1_hiera_b+`, 1024-pixel input |

### Work

1. **Laptop, no GPU:** frame loader, runner and notebook under `kaggle/phase3/`, with CPU tests for the parts that do not need PyTorch.
2. **Kaggle, check run:** install the pinned code without replacing Kaggle's PyTorch (optional CUDA extension off); compare the frame preparation with the official loader on sample frames; track 100 frames to measure speed and memory.
3. **Kaggle, full run:** for each target, give the manifest's box at frame `k`, then track forward and backward, one target at a time. 051 first, then 144. Each prediction file is saved as soon as it is complete. No ground truth is fetched on Kaggle.
4. **Laptop:** score with `scripts/evaluate.py --split development`, draw predicted masks for the owner to look at, record the results.

### Choices to approve

| Choice | Proposal |
|---|---|
| Frames in memory | The official loader reserves one array of about 21 GiB for a clip (calculated), of 29.6 GiB available. Instead, hold the resized 8-bit frames (about 5.3 GiB, calculated) and convert each one when the model asks for it. Model code is unchanged |
| Notebook | A new private notebook; the existing one stays untouched |
| Precision | `float16` autocast; `float32` if it errors or gives invalid values |
| Frame status | Non-empty mask: `visible_prediction`; empty: `not_visible_prediction`. `uncertain` is not used, as no threshold is calibrated |
| Inputs | The notebook fetches the code from this repository at a fixed commit and the two videos from the MOTSynth server. Only the notebook is uploaded from the laptop |

### Resources

| Item | Amount |
|---|---|
| GPU | At most 0.5 h: a check run that stops itself at 8 minutes and a full run that stops itself at 20. Any further run needs new approval |
| Quota | 29.90 of 30 h at last check (8 December) |
| Downloads on Kaggle | Checkpoint 324 MB, videos 286 MB, a few small packages |
| Downloads to the laptop | Prediction files and the run log only |

### Done when

- The frame preparation matches the official loader on the sample frames.
- Each completed target's prediction file passes the evaluator's checks.
- Metrics are recorded with the code commit, checkpoint hash, precision, device, time per frame, peak GPU memory (allocated and reserved) and peak RAM.
- The owner has looked at stills of the predicted masks.
- Any target or frame that did not run is reported as not run.

### Risks

- SAM 2 on Python 3.13 and PyTorch 2.11, and `float16` on a T4, are untested.
- Speed is unknown, so all 6 targets may not fit in the time limit.
- The MOTSynth server is slow, and download time counts against GPU time.
- Three of the six prompt frames show a mostly hidden subject.

## Phase 2 plan (approved 8 December 2026; outcome and deviations in `phase-2-results.md`)

**Objective:** before any model runs, show that frames, timestamps, masks and scores are correct.

### Work

1. **Environment:** a project `.venv` (Python 3.12) with pinned versions of PyAV, NumPy, Pillow, pytest and pycocotools. Other Python installations are not touched.
2. **Decoding** (`retro/media.py`): stream frames one at a time. Each frame carries `frame_index`, integer `pts`, time base, `relative_time_us` and `timestamp_quality`, counted from the first presented frame.
3. **Timestamp tests** on tiny videos made inside the tests: constant rate, non-zero start, variable rate, reordered (B) frames, missing PTS, truncated file, rotation, two video streams.
4. **Prediction format:** one JSON Lines file per target, with a header (sequence, target, `k`, video and manifest hashes, model revision) and one record per frame: status, plus a mask in the ground truth's run-length encoding.
5. **Evaluator** (`retro/evaluate.py`, standard library only): the protocol's counts, metrics, before/after `k`, wrong-subject frames and visible intervals. It rejects duplicate or missing frames, invalid masks and mismatched hashes.
6. **Overlay check** on development sequences 051 and 144: stills of all 6 targets at their first visible frame, `k`, last visible frame and quarter points between. Supporting measure: how well mask outlines sit on image edges at frame offsets -3 to +3.
7. **CI:** run the CPU tests on GitHub Actions.

Phase 3 inference will take its prompt box from the manifest and will not read ground-truth files.

### Choices to approve

| Choice | Proposal |
|---|---|
| Input | MP4 with one video stream; rotated or multi-stream files are rejected with a clear error |
| Export | Still images only; no annotated video, and no playback check until Phase 9 |
| Independent timestamp check | The repository's own MP4 sample-table reader, not `ffprobe` (FFmpeg is not installed; the spec asks for `ffprobe`) |
| Appearance intervals (protocol 1.1) | Ground truth: runs of `visible` frames. Predicted: runs of true-positive frames, so a wrong subject never counts. `ignore` frames and `k` do not break a run. Pair runs one to one by largest overlap; report start and end error, and unpaired runs |

### Resources

| Item | Amount |
|---|---|
| Python packages | About 50 MB download (PyPI file sizes) |
| Sequence 144 video | About 198 MB (archive listing) |
| Disk | Under 1 GB (estimate); 47 GiB free |
| GPU, Kaggle pushes | None |

Validation and test videos are not downloaded or opened.

### Done when

- Each test video's timestamps equal the values it was built with.
- 051 and 144 decode to 1800 frames, and their timestamps agree with the MP4 sample table.
- The evaluator gives hand-calculated counts on small cases: perfect, all negative, all positive, one miss, one false positive, wrong subject, uncertain, empty ground truth.
- On the 6 development targets, ground truth fed back as prediction scores 1.0 and another subject's mask scores no true positives. These are checks of the evaluator, not results.
- pycocotools and the project's mask decoder agree on every mask of 051 and 144.
- Peak memory while decoding is measured and recorded.
- **You** have looked at the overlay stills and confirmed that the masks line up. If they do not, validation stays blocked.

### Risks

- PyAV may not be able to build every test video; any case it cannot build is reported as untested.
- The edge measure may be inconclusive on slow-moving subjects; the visual check decides.
- PyAV and Python 3.13 on Kaggle are not checked until Phase 3.

This phase adds no model results, and nothing toward the portrait query, face recognition or identity linking.
