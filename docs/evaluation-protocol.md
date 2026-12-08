# Evaluation protocol (segmentation component)

**Version:** 0.2, written before any model run. Changes after the first validation run need a new version number and a reason in `decisions.md`.

## What this measures

A **manually prompted** video segmentation component: an operator marks one subject in one frame, and the model follows that subject backward and forward. It does **not** measure portrait-based recognition, identity association or person search. Those compulsory requirements are unmet (see `requirements.md`), and no number produced here may be presented as their accuracy.

## Unit, prompt and target selection

- **Unit:** one (clip, target track) pair.
- **Reference frame `k`:** among frames where the target's ground-truth mask is at least `A_ref` = 1024 pixels and the target is visible in at least 40 frames on each side, the frame closest to the median of the target's visible frames.
- **Frame indices** are 0-based decoded frames (annotation frame minus 1).
- **Prompt:** the tight box around the target's ground-truth mask at frame `k`. This simulates an operator drawing a box. Only frame `k` of the ground truth may reach inference code.
- **Eligible targets:** a valid `k` exists. On sequence 051, 20 of 61 tracks qualify. Version 0.1 required `k` in the middle third of the clip and left only 1 eligible track.
- **Selection:** up to 3 eligible targets per clip, drawn with a recorded random seed. Never chosen after looking at model output.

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
- Development, validation and final test sets are disjoint and listed in a manifest before validation. Prefer static-camera sequences, matching the assignment's fixed-camera example; report moving-camera results separately if used.
- Sequence `051` has been opened during setup, so it belongs to development only.
- MOT17 is real footage and is not used.
- Final test sequences are not run until the configuration is frozen.

## Resources

Record measured wall time, peak GPU memory allocated and reserved, peak process RAM, disk use, device and precision. Calculated estimates are labelled as calculations and are never entered as measurements.

## Open before version 1.0

- Overlay masks on decoded frames to confirm alignment by eye (annotation checks on 051 are in `data-provenance.md`).
- Choose the sequences for each split.
