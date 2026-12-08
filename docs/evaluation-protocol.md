# Evaluation protocol (segmentation component)

**Version:** 1.0, written before any model run. Changes after the first validation run need a new version number and a reason in `decisions.md`.

## What this measures

A **manually prompted** video segmentation component: an operator marks one subject in one frame, and the model follows that subject backward and forward. It does **not** measure portrait-based recognition, identity association or person search. Those compulsory requirements are unmet (see `requirements.md`), and no number produced here may be presented as their accuracy.

## Unit, prompt and target selection

- **Unit:** one (clip, target track) pair.
- **Reference frame `k`:** let `V` be the target's `visible` frames in order. Candidates are the frames in `V` with at least 40 frames of `V` before and 40 after, and a mask of at least `A_ref` = 1024 pixels. `k` is the candidate closest to `V[len(V) // 2]` (the later middle frame when `len(V)` is even). At equal distance the earlier frame wins.
- **Frame indices** are 0-based decoded frames (annotation frame minus 1).
- **Prompt:** the tight box around the target's ground-truth mask at frame `k`. This simulates an operator drawing a box. Only frame `k` of the ground truth may reach inference code.
- **Eligible targets:** a valid `k` exists. On sequence 051, 20 of 61 tracks qualify. Version 0.1 required `k` in the middle third of the clip and left only 1 eligible track.
- **Selection:** the first 3 eligible tracks when sorted by SHA-256 of `"<seed>:<sequence>:<box track id>"`. Never chosen after looking at model output.

The eligibility rule favours subjects that are large enough to mark and present for some time. Results say nothing about subjects outside it.

## Ground-truth state per frame

| State | Rule |
|---|---|
| `visible` | Target mask area ≥ `A_min` = 100 pixels |
| `ignore` | 0 < area < `A_min` |
| `absent` | No target mask |

`ignore` frames and frame `k` are excluded from all scores. Their counts are reported.

## Scoring a frame

`IoU` is between the predicted mask and the **target's** mask. Threshold `T` = 0.5.

| Ground truth | Prediction | Counted as |
|---|---|---|
| visible | mask with IoU ≥ T | TP |
| visible | mask with IoU < T | FP **and** FN |
| visible | none, `uncertain` or `not_processed` | FN |
| absent | mask | FP |
| absent | `not_visible_prediction` | TN |
| absent | `uncertain` or `not_processed` | Neither; counted separately |

A mask on the wrong subject can therefore never be a correct retrieval.

**Wrong-subject frames:** a predicted mask with IoU < T against the target and IoU ≥ T against another track. Reported as its own count and rate, inside the FP total.

## Reported metrics

- Precision, recall, F1 (primary, at T = 0.5); the same at T = 0.75 as a sensitivity check.
- Mean IoU over `visible` frames, with a missing mask counted as 0.
- Wrong-subject count and rate over frames with a predicted mask.
- Coverage: share of scored frames with a definite prediction.
- All of the above for the whole clip, **before `k`** and **after `k`**.
- Micro (summed counts) and macro (mean over units). State the number of clips, targets and frames.
- A zero denominator is reported as `null`, never as 100% or 0%. Macro averages state how many units were defined.

## Time

- **Source timestamp mapping:** pass/fail on known fixtures. Each reported frame must carry the exact presentation timestamp of the decoded frame.
- **Appearance boundary error:** measured separately in frames and seconds. No target is set before a baseline exists.

## Splits

- Split by sequence, never by frame.
- Development, validation and final test sets are disjoint and listed in `manifests/segmentation-v1.json`. Prefer static-camera sequences, matching the assignment's fixed-camera example; report moving-camera results separately if used.
- Sequence `051` has been opened during setup, so it belongs to development only.
- MOT17 is real footage and is not used.
- Final test sequences are not run until the configuration is frozen.

## Sequence selection (fixed before listing the dataset)

- **Seed:** `20261208`.
- **Candidates:** every sequence whose `seqinfo.ini` has `isMoving=0`, except `051`.
- **Order:** candidates sorted by SHA-256 of `"<seed>:<sequence>"`.
- **Picks:** each pick is the earliest unused candidate in the order that meets its condition. If none meets a night or weather condition, that slot takes the earliest unused passing candidate, and this is recorded.
- **Splits, filled in this order, no reuse:**
  - Development: `051` plus the first passing candidate.
  - Validation (4), then test (4): the first passing night sequence (`isNight=1`); then the first passing sequence with a different `weather` value; then the next two passing sequences.
- A candidate **passes** if it meets every rule below and has at least one eligible target. A rejected candidate is recorded with its reason and the next one is taken.

## Annotation pass/fail rules (fixed before fetching other sequences)

| Rule | Fails when |
|---|---|
| Format | `seqinfo.ini` is not 1800 frames, 20 fps, 1920×1080 |
| Frame range | Any box or mask frame is outside 1–1800 |
| Mask size | Any run-length mask does not cover exactly 1920×1080 pixels |
| ID link | A mask ID is not `2000 + box ID` for a box in the same frame, or a frame lists one mask ID twice |
| Visible only | Any two masks in one frame share a pixel (all frames) |
| Missing masks | More than 0.1% of boxes with visibility > 0 have no mask |

The 0.1% allowance was set after seeing only sequence 051, which had none missing.

**ID link was tightened during selection, before any model run.** The first wording linked by `mask id % 1000`. Some sequences repeat the ID `10000` for several people in one frame, and `10000 % 1000` is 0, so those rows could pass as box 0's mask. In sequence 626 the number of such rows equals the number of visible boxes without a mask. The selection was restarted after this change.

Sequences with such rows are rejected, not repaired: 14 of the 23 candidates examined. The chosen sequences are therefore not a random sample of the static ones, and lean toward less crowded scenes (median 15.4 visible people per frame in the 10 selected, 21.1 in the 14 rejected).

## Resources

Record measured wall time, peak GPU memory allocated and reserved, peak process RAM, disk use, device and precision. Calculated estimates are labelled as calculations and are never entered as measurements.

## Required before any validation run

- **Overlay check (Phase 2 exit condition):** draw masks on decoded frames of the development sequences and confirm alignment by eye. No validation sequence is run until it passes. If it fails, the protocol gets a new version.
