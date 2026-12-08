# Handoff: read this first

Written 8 December 2026, updated at the end of Phase 2. It lets a new working session continue without earlier context.

## 1. Where things stand

- **Phases 0, 1 and 2 are done. Phase 3 has run and been scored** (`docs/phase-3-results.md`); the owner has not yet looked at its stills.
- Work is on branch `phase-3-sam2`, pushed. `phase-0-setup` is still the default branch.
- **Deadline: 10 December 2026, 4 PM.** What must be handed in is not confirmed.
- The only local install is the CPU-only `.venv`. Model runs use the private Kaggle notebook `retro-video-lab-phase3` (Phase 3 used 0.53 GPU hours).
- Local only: predictions, stills and demo under `artifacts/phase3/`.

## 2. The most important fact

The assignment is **video-based person search with retrospective tracking**: given a portrait, recognise that person in a recording, link the identity to the body track, and report earlier and later appearances.

The portrait query, automatic face recognition and identity-to-body association are **compulsory and unmet** (`docs/requirements.md`). What is being built is a manually prompted segmentation and tracking component. Never describe it as completed person search. The professor has **not** been asked whether a partial deliverable is acceptable.

## 3. Read in this order

| File | What it is |
|---|---|
| `HANDOFF.md` | This file |
| `docs/phase-ledger.md` | Status, blockers, Phase 1 result |
| `manifests/segmentation-v1.json` | Frozen sequences, splits, targets and checksums |
| `docs/requirements.md` | Met and unmet requirements, permitted claims |
| `docs/evaluation-protocol.md` | Scoring, prompt, split and annotation rules (1.1) |
| `docs/phase-2-results.md` | Test results, development checks, findings, downloads, deviations |
| `docs/MASTER_SPEC.md` | Current specification (V2.5) |
| `docs/data-provenance.md` | MOTSynth access, sizes, checksums, annotation checks |
| `docs/environment.md` | Laptop and Kaggle observations |
| `docs/decisions.md`, `docs/research-log.md`, `docs/spec-changelog.md` | Decisions, sources, spec changes |
| `MASTER_RESEARCH_AND_IMPLEMENTATION_SPEC_V2_4.md` | The original specification as received. **Local only, ignored by Git.** Reference; where it differs, V2.5 applies |

## 4. Owner's instructions and approval conditions

- Work phase by phase. Before each phase give the objective, approach, open decisions and blockers, resources and acceptance criteria, then **wait for approval**.
- Ask before significant downloads, installations, environment changes, external data transfers, Kaggle pushes or GPU runs.
- Manual target selection is acceptable only to test segmentation. It does not replace the original requirement.
- A prediction of the wrong subject must never count as correct. Fix the evaluation protocol before validation.
- Use existing MOTSynth data. No full download, no Blender, no generated replacement data.
- Kaggle-first. No new local CUDA environment, no large local weights.
- SAM 2.1 Base Plus is the provisional baseline, subject to compatibility and resource testing.
- Verify memory use by measurement. GPU hour budgets are adjustable limits, not estimates.
- No JEPA, LLM, custom training or extra architectures without a demonstrated need and discussion.
- Push work to the public repository step by step in very small commits.

## 5. What was done in Phase 0

1. Read the whole V2.4 specification and audited it; checked key claims against primary sources.
2. Created this project folder, with branch `phase-0-setup`.
3. Preserved the Kaggle notebook `shreyassingh26/notebook5f9072987f` in `kaggle/original_snapshot/` with its last run log. Never edit that folder.
4. Rechecked the laptop (read-only) and Kaggle quota.
5. Proved that single MOTSynth sequences can be fetched from the large archives, and downloaded sequence 051 into `data/` (local, ignored).
6. Confirmed on 051 that box IDs, mask IDs and frame numbers agree.
7. Wrote the evaluation protocol and project records.
8. Consolidated the specification into V2.5 to remove contradictions.
9. Created the public repository `github.com/shryssssss-maker/retro-video-lab` and pushed in small commits.

## 6. Main findings

- SAM 2.1 takes prompts only on frames of the video. It cannot search from a separate reference image.
- Its standard video loader holds every frame in memory. Calculated (not measured) at about 21 GiB for one 1800-frame clip: offload to CPU, chunk or stream.
- MOTSynth: CC BY-NC-SA 3.0, 90-second clips, no face portraits mentioned. 90 seconds says nothing about hour-long video.
- MOTSynth boxes include fully hidden people; use the masks as ground truth. Every box without a mask on 051 has visibility 0.
- Annotation frame `n` is decoded frame `n−1`.
- The first reference-frame rule accepted 1 of 61 tracks on 051; the current rule accepts 20.

## 7. Phase 1 result and what comes next

- Splits: development 051, 144; validation 398, 518, 267, 728; test 733, 151, 497, 077; up to 3 targets each (30 targets). Do not change them by hand: `scripts/select_data.py` regenerates the manifest.
- 14 candidate sequences were rejected for a mask ID defect (`10000` shared between people). The splits lean toward less crowded scenes.
- Only the development videos (051, 144) are local. The others are in the three `MOTSynth_N.zip` archives named in the manifest.
- The dataset server is slow; run long fetches in the background.
- Phase 2 added the `retro/` package (decoding, timestamps, prediction format, scoring), `scripts/evaluate.py`, `scripts/verify_development.py` and `scripts/overlay.py`. None of it depends on a model or recognition method.
- **Overlay check:** passed. Stills are in `artifacts/overlay/` (local only).
- Owner's direction: keep building shared infrastructure and the synthetic-character prototype; CR-01 to CR-03 stay marked unresolved.
- **Current priority (owner, 9 December):** improve model performance. Phase 4 is paused. The plan is `docs/experiment-plan.md`, **awaiting approval**; no GPU job before it. Benchmark frozen in `manifests/general-vos-v1.json`.
- The owner asked about, and has not approved, a basic portrait-search prototype.
- Never send a file edit and a `kaggle kernels push` at the same time: push only after the edit is confirmed.

## 8. Commands

Tests and development checks:

```
.\.venv\Scripts\python.exe -m pytest -q tests
```

```
.\.venv\Scripts\python.exe scripts/verify_development.py
```

```
.\.venv\Scripts\python.exe scripts/overlay.py
```

Quota and notebook status (read-only):

```
kaggle quota
```

```
kaggle kernels status shreyassingh26/notebook5f9072987f
```

If they say "Authentication required" while `kaggle auth login` says you are already logged in, run `kaggle auth login --force`.

List or fetch one file from a dataset archive:

```
python -I scripts/remote_zip.py list https://motchallenge.net/data/MOTSynth_mot_annotations.zip 051
```

```
python -I scripts/remote_zip.py get https://motchallenge.net/data/MOTSynth_mot_annotations.zip mot_annotations/051/gt/gt.txt data/motsynth/051/mot
```

## 9. Repository rules

- The repository is **public**. Keep out datasets, weights, credentials, local machine paths and the original V2.4 file.
- A normal `kaggle kernels push` runs the notebook. Every push needs approval.
- Last recorded quota: 29.90 of 30 GPU hours, refreshing 12 December 2026 00:00 UTC.

## 10. Not verified

- Any validation or test sequence; repeatability of a model run.
- Video of any sequence except 051 and 144 (annotations of the 10 selected sequences are checked).
- Rockstar's GTA V terms for MOTSynth; current status of NIST FIVE and FRTE.
- V2.5 wording was partly normalised by search-and-replace and has not been proofread end to end; fix awkward or stale sentences when found.
