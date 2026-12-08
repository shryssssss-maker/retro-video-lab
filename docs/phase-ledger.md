# Phase ledger

Statuses: `not_started`, `awaiting_approval`, `in_progress`, `blocked`, `passed`.

| Phase | Status | Evidence |
|---|---|---|
| 0 Environment, data access, scope | `passed` (8 December 2026) | `environment.md`, `data-provenance.md`, `requirements.md`, `evaluation-protocol.md` 0.2 |
| 1 Data protocol and splits | `passed` (8 December 2026) | `evaluation-protocol.md` 1.0, `manifests/segmentation-v1.json`, `data-provenance.md` |
| 2 Media and evaluator | `not_started` | |
| 3 SAM 2.1 Base Plus test | `not_started` | |
| 4–10 | `not_started` | |

## Blockers

| Blocker | Blocks |
|---|---|
| CR-01 to CR-03 unmet; professor not asked whether a partial deliverable is acceptable | Any claim of completing the assignment |
| Deadline unknown | Scheduling |
| Training requirement unknown | Phase 7 |

## Open technical risks

- SAM 2 on Python 3.13 and PyTorch 2.11, and precision on T4: untested.
- Memory and speed: unmeasured.
- PyAV on Kaggle: not checked.
- Masks have not been compared with decoded frames by eye.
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

## Phase 2 (not yet proposed for approval)

Media decoding with exact timestamps, the evaluator, and the overlay check that gates validation.
