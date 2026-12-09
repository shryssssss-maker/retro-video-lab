# Photo-search prototype: results (9 December 2026)

**Scope:** computer-generated characters in the two MOTSynth **development** videos. Not validated on real footage, and not general person search.

**Portraits are not independent.** No separate renders exist, so each portrait is a crop from the same recording it is searched in. Frames within 2 s of the portrait are not searched. Lighting, clothing and camera are therefore the same, which makes matching easier than a real query would be.

## Pipeline

| Step | Component | Replaceable |
|---|---|---|
| Faces in the video and the portrait | OpenCV YuNet (2023mar) | yes |
| Face embedding | OpenCV SFace (2021dec) | yes |
| Match or "inconclusive" | `retro/search.py` | threshold set on calibration characters |
| Face to body (**automatically inferred**, no renderer data) | box plus head and chest points | yes |
| Tracking both ways | SAM 2.1 Base Plus, `bfloat16` | yes (`Segmenter`) |
| Re-check the face while tracking | `retro/search.py: verify` | yes |
| Times, annotated video, clips | `retro/export.py` | |

Renderer annotations are used **only to score**. They never choose the person or the body.

## Recognition

Library: 72 characters with at least 10 face sightings of 40 px or more; 36 for calibration, 36 held back. Threshold 0.350 (1% false accepts on calibration face tracks). Chain-level equal error rate on held-back characters: 28%.

| Held-back characters, 36 queries each | Correct | Wrong person | Inconclusive |
|---|---:|---:|---:|
| Character is in the video | 19 | 10 | 7 |
| Character is not in the video | 36 refused | 0 | |

On calibration characters, 4 of 36 absent queries were wrongly accepted, so the zero above is not a guarantee.

**Faces are often unavailable:** of large person sightings, a usable face was found in 36% (video 144) and 21% (051).

## Face to body

Share of matches where the prompt-frame mask overlaps the matched person's true mask by at least half.

| Prompt | Calibration | Held back |
|---|---:|---:|
| Estimated body box | 19 of 31 | 13 of 28 |
| Two points | 20 of 31 | 22 of 28 |
| **Box and two points (chosen on calibration)** | **22 of 31** | **20 of 28** |

## End to end

All 29 held-back matches (19 recognised correctly, 10 wrongly), whole 90 s videos, protocol 1.1 at IoU 0.5, scored against the **queried** character. Wrong recognitions count as failures.

| | Precision | Recall | F1 | Wrong-subject rate |
|---|---:|---:|---:|---:|
| Tracking alone | 0.069 | 0.214 | 0.104 | 0.640 |
| With the face re-check | 0.362 | 0.171 | 0.232 | 0.306 |

10 of 29 queries score zero after the re-check (the match was on the wrong person or no frames survived).

The re-check rule was written after seeing the first two tracked queries, so it is not an untouched test of that rule. Frames it rejects are reported as `uncertain`, not removed. An earlier 8-query sample gave F1 0.373; the full set is the number to use.

## Failures

- Most people are too small or turned away for a usable face.
- 10 of 36 present characters were matched to someone else.
- The face-to-body guess fails when the body is mostly hidden.
- Tracking loses the person after they leave, and recall stays low: most true appearances are missed.
- A reference with no detectable face (2 of 72 portraits) is inconclusive.

## Not done

- Independently rendered portraits.
- The separate verification study on DigiFace (prepared in `face-verification-plan.md`; its download is not approved).
- Any validation or test video, and any real footage.
- A one-image command (`photo_search.py query`) has not been run end to end.
- A screen to upload the portrait.

```
python scripts/photo_search.py index | evaluate | track
python scripts/association_test.py
python scripts/verify_tracks.py
```

## Tightening the re-check (stretch gate)

A manual look at one result (character 144_2000, whole video) found 3 of 4 reported appearances on other characters. Two were stretches kept by a few chance face hits just below the threshold; one was a look-alike face (similarity 0.42 to 0.51 against 0.44 to 0.62 for the right person). The re-check now also drops a tracked stretch, apart from the one holding the match, unless the median face similarity inside it reaches a gate.

The gate was chosen on 12 **calibration** matches (a seeded sample of 31, tracked separately from the 29 held back), then frozen at 0.30 and scored once on the 29 held-back matches.

| Gate | Precision | Recall | F1 | Wrong-subject rate |
|---|---:|---:|---:|---:|
| none (earlier rule) | 0.535 | 0.195 | 0.286 | 0.048 |
| 0.30 (chosen) | 0.555 | 0.195 | 0.289 | 0.049 |
| 0.35 | 0.566 | 0.191 | 0.286 | 0.051 |
| 0.40 | 0.563 | 0.176 | 0.268 | 0.039 |
| 0.45 | 0.553 | 0.169 | 0.259 | 0.040 |
| 0.50 | 0.553 | 0.169 | 0.259 | 0.040 |

Held-back result with the frozen gate of 0.30:

| | Precision | Recall | F1 | Wrong-subject rate |
|---|---:|---:|---:|---:|
| Earlier re-check | 0.362 | 0.171 | 0.232 | 0.306 |
| With the gate | 0.432 | 0.169 | 0.243 | 0.209 |

The gain is modest: on the 12 calibration matches the differences between gates are within noise (the sample is small), so the choice of 0.30 is weakly supported. The calibration matches are mostly clean already (wrong-subject 5%), while the held-back set still has 21% wrong-subject frames, which are look-alike faces and wrong initial matches that a similarity gate cannot fix.
