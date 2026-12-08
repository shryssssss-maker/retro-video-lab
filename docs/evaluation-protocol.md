# Evaluation protocol (segmentation component)

**Version:** 1.1, written before any model run. Changes after the first validation run need a new version number and a reason in `decisions.md`.

## Changes in 1.1

Selection rules, thresholds and splits are unchanged. `manifests/segmentation-v1.json` was not regenerated and still records 1.0.

| Change | Reason |
|---|---|
| Prediction file format defined | Fixed before any model exists, so it cannot be shaped around a result |
| Scoring written as exact formulas | 1.0 left room for two implementations to differ (threshold comparison, rate denominators, averaging) |
| Appearance runs defined | 1.0 asked for boundary error without saying how runs are formed or paired |
| Two predicted-run measures, not one | Runs built only from correct frames always lie inside true runs, so they cannot show an appearance reported early or where there is none |
| Evaluator rejects inconsistent input | Silently filling a missing frame would change scores |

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

`ignore` frames and frame `k` are excluded from all scores. Their counts are reported. The remaining frames are the **scored frames**.

**Known limit of the ground truth:** a subject entering or leaving at the picture border can be visible for frames that have no mask, so those frames count as `absent` (`phase-2-results.md`, finding 1). No rule compensates for this.

## Scoring a frame

`IoU = |P ∩ G| / |P ∪ G|` between the predicted mask `P` and the **target's** mask `G`, in pixels. With no predicted mask it is 0. Threshold `T` = 0.5. "IoU ≥ T" is tested in integers (`2·|P ∩ G| ≥ |P ∪ G|`; at 0.75, `4·|P ∩ G| ≥ 3·|P ∪ G|`), so a value exactly on the threshold counts.

| Ground truth | Prediction | Counted as |
|---|---|---|
| visible | mask with IoU ≥ T | TP |
| visible | mask with IoU < T | FP **and** FN |
| visible | none, `uncertain` or `not_processed` | FN |
| absent | mask | FP |
| absent | `not_visible_prediction` | TN |
| absent | `uncertain` or `not_processed` | Neither; counted separately |

A mask on the wrong subject can therefore never be a correct retrieval.

**Wrong-subject frames:** a scored frame with a predicted mask that has IoU < T against the target and IoU ≥ T against another mask in that frame, of any size. Reported as its own count and rate, inside the FP total.

## Reported metrics

| Metric | Definition |
|---|---|
| Precision | `TP / (TP + FP)` |
| Recall | `TP / (TP + FN)` |
| F1 | `2·TP / (2·TP + FP + FN)` |
| Mean IoU | Sum of IoU over scored `visible` frames ÷ their number; a missing mask counts as 0 |
| Wrong-subject rate | Wrong-subject frames ÷ scored frames with a predicted mask |
| Coverage | Scored frames with status `visible_prediction` or `not_visible_prediction` ÷ scored frames |

- Precision, recall, F1 and wrong-subject counts are given at T = 0.5 (primary) and 0.75 (sensitivity check).
- Everything above is given for the whole clip, **before `k`** and **after `k`**.
- **Micro:** counts and IoU sums are added over all units, then the formulas applied. **Macro:** the unweighted mean of the units' values, leaving out `null`, stating how many units had a value. State the number of clips, targets and frames.
- A zero denominator is reported as `null`, never as 100% or 0%.

## Appearance runs

Measured for the whole clip at T = 0.5. `ignore` frames and frame `k` are **neutral**. A **run** is a longest stretch of consecutive frames that are each positive or neutral, cut back to its first and last positive frame; a stretch with no positive frame is not a run. Runs are written as `[start, end)`.

| Kind | Positive frames |
|---|---|
| True runs | Scored `visible` frames |
| Correct runs | TP frames. Shows late starts and early ends, and gaps |
| Reported runs | Scored frames with a predicted mask, right or wrong. Also shows early starts, late ends and false appearances |

Correct runs and reported runs are each paired with the true runs separately:

- The weight of a pair is the number of TP frames inside both runs. A pair of weight 0 is never made, so a run that is only on the wrong subject pairs with nothing.
- Pairs are taken in order of weight, highest first (ties: earlier true start, then earlier predicted start). Each run is used once.
- **Start error** is predicted first frame minus true first frame; **end error** is predicted last frame minus true last frame. Negative means earlier. Seconds come from the frames' timestamps.
- Report the number of pairs, unpaired true runs and unpaired predicted runs, and the mean and median absolute start and end errors (`null` with no pairs). Over several units, the counts are added and the errors pooled.

No target is set before a baseline exists.

## Prediction files

One JSON Lines file per unit. The first line is a header:

```json
{"format": "retro-predictions/1", "sequence": "051", "mask_track_id": 2009,
 "reference_frame": 51, "manifest_sha256": "…", "video": {"bytes": 0, "crc32": "…"},
 "time_base": [1, 10240], "target_source": "manual_prompt",
 "producer": {"name": "…", "revision": "…"}}
```

(Shown wrapped; it is one line in the file.) Then one line for every frame, in order:

```json
{"frame": 0, "pts": 0, "t_us": 0, "status": "visible_prediction", "rle": "…"}
```

- `status` is `visible_prediction`, `not_visible_prediction`, `uncertain` or `not_processed`.
- `rle` is present only with `visible_prediction`: a non-empty 1080×1920 mask in COCO compressed run-length encoding, as in the ground truth.
- `pts` is the decoded frame's presentation timestamp in `time_base` units; `t_us` is `(pts − first pts) × time_base` in microseconds, rounded to the nearest.
- `target_source` records how the subject was chosen. Only `manual_prompt` exists; automatic recognition is not built.

The evaluator **rejects** a file whose header does not match the manifest (sequence, target, `k`, manifest hash, video size and CRC-32), ground-truth files whose SHA-256 differs from the manifest, frame lines that are not exactly 0–1799 in order, an unknown status, a missing or extra or empty or wrong-sized mask, timestamps that do not increase, and a `t_us` that does not match its `pts`.

## Time

- **Source timestamp mapping:** pass/fail on known fixtures. Each reported frame carries the exact presentation timestamp of the decoded frame. The evaluator checks timestamps only for consistency; that they equal the video's is checked where the video is decoded.
- **Appearance boundary error:** see *Appearance runs*; it is a prediction-quality measure, separate from timestamp mapping.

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

- **Overlay check (Phase 2 exit condition):** draw masks on decoded frames of the development sequences and confirm alignment by eye. No validation sequence is run until it passes. If it fails, the protocol gets a new version. **Status:** stills generated, awaiting the owner's confirmation.
