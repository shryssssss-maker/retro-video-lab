# Decision log (all 8 December 2026, approved by the owner unless noted)

| # | Decision | Reason |
|---|---|---|
| D1 | Manual target selection for testing the segmentation component only | SAM 2.1 prompts attach to video frames; no automatic reference retrieval exists in the stack. Not a substitute for CR-01 to CR-03 |
| D2 | A frame is retrieved only if IoU with the selected target is at least 0.5 | Presence-only scoring could reward the wrong subject |
| D3 | MOTSynth, one sequence at a time; no full download, rendering or new data | Existing annotated synthetic data |
| D4 | Kaggle-first; no new local CUDA environment or large local weights | Disk and VRAM limits; other projects' environments |
| D5 | SAM 2.1 Base Plus, provisional | Subject to compatibility and resource testing |
| D6 | Offload frames and chunk long clips; measure actual memory | The standard loader holds every frame |
| D7 | GPU hour limits are adjustable planning limits | Nothing is measured yet |
| D8 | One consolidated spec (`MASTER_SPEC.md`, V2.5); V2.4 kept in Git history and as a local copy | Remove contradictory appendices |

## Choices made during setup, open to change

| # | Choice | Reason |
|---|---|---|
| S1 | Project folder `Documents\retro-video-lab`, branch `phase-0-setup` | Permanent location |
| S2 | Evaluation protocol 0.2: box prompt, reference frame near the middle of the target's visible span, 100-pixel minimum area, up to 3 targets per clip | Fixed before any validation run. 0.1 left 1 eligible track of 61 on clip 051 |
| S3 | Sequence 051 is development only | Opened during setup |
| S4 | Public GitHub repository, small commits pushed as work proceeds (owner's request) | Datasets, weights, credentials and the untouched V2.4 file stay out |
| S5 | Protocol 1.0, with the overlay check as a Phase 2 exit condition before any validation run (approved with Phase 1) | Selection needs no decoded video; the check still precedes any result that depends on it |
| S6 | ID-link rule tightened to `mask ID = 2000 + box ID`, no repeats, and selection restarted (not separately approved) | The first wording let shared `10000` IDs pass as box 0 |
| S7 | Sequences with that defect are rejected, not repaired | No reliable way to assign those masks; leaves a bias toward less crowded scenes |
| S8 | Protocol 1.1: exact formulas, prediction file format, appearance runs (approved with Phase 2) | Fixed before any model exists |
| S9 | Second run measure, "reported runs", beside the approved "correct runs" (not separately approved) | Correct runs alone cannot show an early or false appearance |
| S10 | Own sample-table reader for the independent timestamp check; no `ffprobe` or MP4 library | Libraries tried did not give per-frame times (`phase-2-results.md`) |
| S11 | MP4 with one unrotated video stream only; other input rejected (approved with Phase 2) | Nothing is converted silently |
| S12 | Border annotation gap documented, scoring unchanged (open to the owner's change before validation) | Changing a scoring rule needs the owner's decision |
| S13 | Frames held as resized 8-bit and converted on request (approved with Phase 3, 9 December) | Same values as the official loader at about a quarter of the memory |
| S14 | SAM 2 CUDA extension built, official defaults, `float16` | Owner's condition not to change inference behaviour |
| S15 | Both T4s of one session used, one target per GPU (not separately approved beforehand) | Same quota, same inference, needed to finish |
| S16 | Full run extended to 24 minutes, about 0.57 hours in total (approved 9 December) | A mistaken repeat check run had used part of the allocation |
