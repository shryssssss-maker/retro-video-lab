# retro-video-lab

Retrospective video segmentation and tracking: mark one subject in one frame, then follow that subject backward and forward and report masks and timestamps.

**This is not a video-based person-search system.** The assignment it comes from also requires recognising a person from an external portrait and linking that identity to a body track. Both are compulsory and currently **unmet**. See [docs/requirements.md](docs/requirements.md).

## Status

Phase 1 (data splits) is done: sequences and targets are frozen in `manifests/segmentation-v1.json`. Phase 2 (decoding, timestamps, scoring) is done. Phase 3 ran SAM 2.1 Base Plus from hand-marked boxes on 6 development targets: F1 0.23 at IoU 0.5 over all frames, ranging from 0.83 to 0.01 per target, with frequent switches to the wrong person ([docs/phase-3-results.md](docs/phase-3-results.md)). These are not person-search results. Nothing has been trained.

## Plan

| Item | Choice |
|---|---|
| Data | MOTSynth (CC BY-NC-SA 3.0), single sequences only, not stored in this repository |
| Model | SAM 2.1 Base Plus, provisional |
| Compute | Kaggle for model runs; the laptop for code and tests |
| Media and ML | PyAV, FFmpeg, PyTorch |

## Layout

| Path | Contents |
|---|---|
| `docs/MASTER_SPEC.md` | Full specification |
| `docs/requirements.md` | What is and is not met |
| `docs/evaluation-protocol.md` | Scoring rules, fixed before validation |
| `docs/phase-ledger.md` | Phase status and next step |
| `docs/` | Decisions, environment, research and data records |
| `scripts/remote_zip.py` | Fetch one file from a remote ZIP |
| `scripts/check_motsynth.py` | Annotation pass/fail checks for one sequence |
| `scripts/select_data.py` | Rebuild the split manifest (fetches annotations only) |
| `manifests/` | Frozen sequences, targets and checksums (MOTSynth, CC BY-NC-SA 3.0) |
| `retro/` | Decoding, timestamps, masks, prediction format and scoring |
| `scripts/evaluate.py` | Score prediction files against the manifest |
| `scripts/verify_development.py`, `scripts/overlay.py` | Checks and stills on development sequences |
| `tests/` | CPU tests, also run by GitHub Actions |
| `kaggle/phase3/` | Frame loader, tracker, run script and notebook for SAM 2.1 |
| `scripts/overlay_predictions.py`, `scripts/make_demo.py` | Stills and a demo clip from predictions |
| `kaggle/original_snapshot/` | Untouched copy of the environment-check notebook |

## Run the tests

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q tests
```

## Fetch one MOTSynth file

```
python -I scripts/remote_zip.py list https://motchallenge.net/data/MOTSynth_1.zip
```
