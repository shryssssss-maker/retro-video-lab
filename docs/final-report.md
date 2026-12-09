# Final report: video person search with retrospective tracking (prototype)

Status date: 9 December 2026. Read with `requirements.md`, `photo-search-results.md` and `people-tracker-comparison.md`.

## What was built

Give a portrait and a video. The system recognises the person automatically (or answers "inconclusive"), follows them backward and forward from where they were recognised, and returns a highlighted video, appearance times and downloadable clips. A small web page (`app/`) and a command (`scripts/photo_search.py query`) run the whole chain; nothing is selected by hand.

1. **Recognition:** OpenCV YuNet finds faces, SFace turns each into a vector; the portrait is compared with every face in the video. The best face is accepted only if it is above a threshold (0.35, chosen on calibration data) and clearly ahead of the rest, else "inconclusive".
2. **Face to body:** a box and two points estimated from the face position (geometry only, no renderer data) prompt the tracker.
3. **Following:** SAM 2.1 (Base+) follows that body forward and backward over the whole video.
4. **Optional checks** (selectable on the page): none (default); a clothing-colour check; a face re-check.
5. **Output:** annotated MP4, one clip per appearance, timestamp CSV.

Recognition and segmentation are separate modules, so either can be replaced.

## Measured results (computer-generated characters only)

Data: two MOTSynth development videos (90 s each), 72 characters, portraits cropped from the same recordings. Settings were chosen on a calibration half; the numbers below are on the 36 held-back characters.

| Stage | Result |
|---|---|
| Recognition, character present | 19 correct, 10 wrong, 7 inconclusive (of 36) |
| Recognition, character absent | 36 of 36 correctly refused (4 of 36 wrongly accepted on calibration) |
| Face usable at all | 36% of characters (video 144), 21% (video 051) |
| Face to right body (box and points) | 20 of 28 (held back) |
| People tracker comparison, 6 targets | F1 0.22 to 0.28, no clear winner (`people-tracker-comparison.md`) |

End to end on the 29 held-back matches (scored against the queried character, wrong recognitions count as failures):

| Following mode | Precision | Recall | F1 | Wrong-person frames |
|---|---:|---:|---:|---:|
| Follow only, no checks | about 0.07 | 0.21 | 0.10 | 64% |
| Follow + clothing check | 0.23 | 0.15 | 0.18 | 33% |
| Face re-check (earlier rule) | 0.36 | 0.17 | 0.23 | 31% |
| Face re-check + stretch gate (frozen) | 0.43 | 0.17 | 0.24 | 21% |

These are low. Recall is below 0.25 in every mode: most true appearances are missed, and a fifth to two thirds of highlighted frames are on the wrong person depending on the mode.

## Informal real-person checks (not a measured accuracy)

The owner recorded their own videos with a separate photo as portrait. These are single informal checks, judged by eye, with no ground truth.

- **Video 1 (6 s, one person):** found them (similarity 0.62). The face re-check cut the track when they turned away; follow mode kept all 367 frames. The clothing check kept only 72 of 367 frames, so it does not transfer to real footage.
- **Video 2 (17.8 s):** matched (0.68) and followed the whole video.
- **Video 3 (about 50 s):** matched strongly (0.72) but the tracker lost the person after one frame. A retry from other well-matching frames was added; its outcome is reported separately if it finished in time.
- The very first real portrait failed with "no usable face" because phone photos 4000 px tall defeated the face detector; the picture is now shrunk first.

## Failures and limits (honest)

- **Not validated on real people or real footage.** Real checks above are anecdotes.
- **Look-alike faces:** a character was matched to someone else in 10 of 36 held-back cases; one 144_2000 result had 3 of 4 reported appearances on other characters.
- **Tracker jumps:** SAM 2.1 follows shapes, not identities, and can slide onto another person when they overlap. A stronger tracker (DAM4SAM, SAMURAI, SAM2Long, SAM 2.1 Large) was not clearly better on 6 targets; SAM2Long did not finish.
- **Face-to-body guess:** right about 60 to 70% of the time. A replacement using SAM 2.1's automatic mask generator was tested and was worse (9 of 44 versus 18 of 30), so it was not used.
- **Tracker can lose a person at once** (video 3), e.g. when cut off by the frame edge.
- **Rules written after seeing data:** the face re-check was written after seeing the first two tracked matches. The stretch gate was chosen on 12 calibration matches and scored on the held-back set once; the follow-mode variants were then scored on the same held-back set (three looks in total). The calibration table for anchor floors was overwritten by a later run, so those figures are recorded here and in `photo-search-results.md` from the console output.
- **Same-recording portraits make recognition easier than a real search** (disclosed; the page notice was removed at the owner's request, the limit remains).
- Local-only: the web page runs on the laptop GPU; a 90 s video takes about 4 minutes.

## What it may and may not claim

May claim: an end-to-end working prototype on computer-generated characters that recognises from a portrait automatically, reports inconclusive, follows the person backward and forward and produces times and clips, with the measured errors above.

May not claim: general-purpose person search on real footage; that it identifies people reliably; that it is validated beyond the synthetic development videos.

## Recommended next step

Use a body-ID design: detect every person, give each a persistent ID with a multi-person tracker and appearance re-identification, link the matched face to an ID once, and highlight that ID from start to end. This needs a person detector and tracker (new models, not approved or built). It removes the face-to-body guess and most tracker jumps.

## Reproducing

`photo_search.py evaluate` (recognition), `track --split calibration|evaluation` (tracking), `tune_recheck.py`, `tune_appearance.py`, `appearance.py`, `body_segment.py`, `pedestrian.py merge-and-score`. Weights and videos are not in the repository.
