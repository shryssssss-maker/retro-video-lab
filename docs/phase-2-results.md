# Phase 2 results: media, evaluator and overlay (8 December 2026)

No model was run. Nothing here measures tracking, recognition or person search.

**Status:** passed. Built and tested on 8 December; the owner confirmed the overlay stills on 9 December 2026.

## Tests

146 passed, 0 failed, 0 skipped: on the laptop (Windows, Python 3.12.10) and on GitHub Actions (Linux, Python 3.12 and 3.13).

| File | Tests | Covers |
|---|---:|---|
| `tests/test_media.py` | 24 | Timestamps on generated clips (constant, non-zero start, variable, reordered frames), truncated, rotated, two streams, wrong container, missing PTS |
| `tests/test_masks.py` | 84 | Run-length code against `pycocotools` |
| `tests/test_evaluate.py` | 16 | Hand-worked counts, metrics, runs and averaging |
| `tests/test_predictions.py` | 22 | Accepted format, each rejection rule, scoring end to end |

## Development sequences (`scripts/verify_development.py`)

| Check | 051 | 144 |
|---|---|---|
| Size and CRC-32 match the manifest | yes | yes |
| Frames decoded | 1800 | 1800 |
| Frame `n` is at exactly `n` × 50 ms | yes | yes |
| Decoder timestamps equal the MP4 sample tables | yes | yes |
| Masks where `pycocotools` disagrees | 0 of 7,148 | 0 of 27,437 |
| Time to decode every frame to RGB (laptop CPU) | 12.9 s | 20.9 s |
| Peak process memory while decoding | 83 MB | 84 MB |

Video SHA-256: 051 `0d3155f88189ba22b0a842ddc9306b00bdc01d2a398e22b02d7eb481503a7ee2`, 144 `4b149332c87c8fcf396482c4225576922f5c89a872e67b921b7207764b3dc43a`.

**Evaluator sanity checks** on the 6 development targets. These feed ground truth to the evaluator and are not results of any system.

| Input | TP | FP | FN | Wrong subject | Correct runs paired |
|---|---:|---:|---:|---:|---|
| Each target's own mask | 1,595 | 0 | 0 | 0 | 87 of 87, no error |
| Another subject's mask | 0 | 10,152 | 1,595 | 10,152 | 0 of 87 |

## Overlay check

Stills are in `artifacts/overlay/` on the laptop. They are dataset pictures, so they are not in the public repository. `scripts/overlay.py` regenerates all but the two `*_edge_*` stills, which were made once to illustrate the finding below.

**Supporting measure:** strength of image edges under each mask outline, with the mask taken from a nearby frame.

| Offset (frames) | -3 | -2 | -1 | **0** | +1 | +2 | +3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 051, mean strength | 12.9 | 13.6 | 15.1 | **27.4** | 15.2 | 13.5 | 12.9 |
| 144, mean strength | 6.1 | 6.5 | 7.7 | **17.8** | 7.6 | 6.5 | 6.1 |

Offset 0 is the best fit for 98.6% of 211 moving-subject samples in 051 and 99.7% of 1,521 in 144. This supports the frame numbering; the visual check decides.

**Visual check (owner, 9 December 2026): passed.** In both offset comparisons the middle, unshifted mask fits. The whole-frame stills highlight everyone, and the remaining stills highlight the correct person.

## Findings

1. **Ground truth can miss a subject at the picture border.** In 051 a person is plainly visible at frame 51 with no box or mask; both start at frame 52 with 8,447 pixels already showing. In 144, target 2056 has 172,964 pixels at frame 22 and none at frame 23, where an arm, hand and leg are still visible. Of 199 appear or disappear events of the development targets, 10 happen with a mask of at least 1024 pixels touching the border. How many frames are affected has not been counted.
   - Effect: a correct mask in such a frame counts as a false positive, and a miss there is not counted. Reported-run boundaries can look early or late when they are right.
2. **Several prompt frames show a mostly hidden subject.** Box visibility at `k`: 0.95, 0.14, 0.05 (051); 0.77, 0.32, 0.91 (144). `k` is chosen by position in time, not clarity. Targets stay as frozen; Phase 3 results should be read with this in mind.
3. **Targets are absent most of the time.** They are `visible` in 1,595 of 10,707 scored development frames, in 87 separate appearances.

## Independent timestamp check: library comparison

Tried before writing code, in a throwaway environment since removed.

| Candidate | Outcome |
|---|---|
| `pymp4` 1.4.0 | Does not decode `ctts` or `elst`, which 051 needs; pins a 2016 dependency |
| `pymediainfo` 7.0.1 | Summary values only, no per-frame times; reported 18 frames for an 8-frame delayed-start clip |
| `ffprobe` packages | Same FFmpeg demuxer as PyAV, so not independent |

The repository's existing table reader was extended with those two tables (`retro/mp4_index.py`). No dependency was added.

## Downloads and storage

| Download | Bytes |
|---|---:|
| 10 packages for `.venv` | 49,942,815 |
| Sequence 144 video | 198,206,577 |
| Library comparison, fetched twice | about 8,000,000 (plus build tools, not measured) |
| Archive listings, rerunning selection twice | about 1,400,000 |
| **Total** | **about 258 MB** |

| Added on disk | Bytes |
|---|---:|
| `.venv` | 167,692,876 |
| Sequence 144 video | 198,139,372 |
| Overlay stills and sanity files (`artifacts/`) | 25,839,303 |

Free space on the drive fell from 50.88 to 50.23 GB over the phase, which also includes unrelated activity. No GPU time, Kaggle push or PyTorch install.

## Deviations from the approved plan

| Deviation | Reason |
|---|---|
| A second interval measure, "reported runs", was added beside the approved one | The approved correct-frame runs always lie inside true runs, so they cannot show an early or false appearance |
| Missing-PTS handling is tested on the timestamp code only, not on a video file | No MP4 with a missing PTS was built |
| Phase 1 scripts now import the shared package; selection ignores local videos; downloads appear only when complete | One copy of the mask code; a half-downloaded video broke a rerun. The manifest is byte-identical (`9e717f9b…`) |
| Extra stills: whole frames, ±3-frame comparisons, two border examples | To make the visual check meaningful and to show finding 1 |

Rerunning selection re-read validation and test **annotations** to confirm the manifest. Their videos were not downloaded or opened, and no predictions exist for them.

## Not verified

- PyAV on Kaggle itself.
- Video of any validation or test sequence.
- Anything about a model.
