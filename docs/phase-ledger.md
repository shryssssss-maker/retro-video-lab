# Phase ledger

Statuses: `not_started`, `awaiting_approval`, `in_progress`, `blocked`, `passed`.

| Phase | Status | Evidence |
|---|---|---|
| 0 Environment, data access, scope | `passed` (8 December 2026) | `environment.md`, `data-provenance.md`, `requirements.md`, `evaluation-protocol.md` 0.2 |
| 1 Data protocol and splits | `passed` (8 December 2026) | `evaluation-protocol.md` 1.0, `manifests/segmentation-v1.json`, `data-provenance.md` |
| 2 Media and evaluator | `awaiting_approval`: built and tested, overlay check needs the owner's eyes | `phase-2-results.md`, `evaluation-protocol.md` 1.1 |
| 3 SAM 2.1 Base Plus test | `not_started` | |
| 4–10 | `not_started` | |

## Blockers

| Blocker | Blocks |
|---|---|
| CR-01 to CR-03 unmet; professor not asked whether a partial deliverable is acceptable | Any claim of completing the assignment |
| Deadline unknown | Scheduling |
| Training requirement unknown | Phase 7 |
| Overlay stills not yet confirmed by the owner | Any validation run |

## Open technical risks

- SAM 2 on Python 3.13 and PyTorch 2.11, and precision on T4: untested.
- Memory and speed: unmeasured.
- PyAV on Kaggle: not checked (it passes the tests on Linux with Python 3.13 in CI).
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
