# Phase ledger

Statuses: `not_started`, `awaiting_approval`, `in_progress`, `blocked`, `passed`.

| Phase | Status | Evidence |
|---|---|---|
| 0 Environment, data access, scope | `passed` (8 December 2026) | `environment.md`, `data-provenance.md`, `requirements.md`, `evaluation-protocol.md` 0.2 |
| 1 Data protocol and splits | `awaiting_approval` | |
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
- Only one sequence has been inspected.

## Phase 1 plan (needs approval)

**Objective:** fix which sequences and targets are used before any model runs.

**Approach**
1. Read `seqinfo.ini` for all sequences (a few MB of partial requests) and list the static-camera ones.
2. With a recorded seed, choose 2 development (051 plus 1), 4 validation and 4 test sequences from the static ones, varying day/night and weather.
3. Fetch box and mask files for those sequences only; run `check_motsynth.py` on each.
4. Select up to 3 eligible targets per sequence with the same seed and write a manifest with checksums.

Test-sequence annotations are read only to select targets and verify files.

**Downloads:** about 40 MB of annotations on the laptop (estimate). Video stays remote until a Kaggle run needs it.
**GPU:** none. **Installs:** none.

**Done when:** a manifest lists every sequence, split, target, reference frame and checksum; each sequence passes the annotation checks; protocol is version 1.0.
