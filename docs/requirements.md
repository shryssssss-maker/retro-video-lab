# Requirement status

**This project is not a completed video-based person-search system.** What can currently be built is a manually prompted segmentation and tracking component.

## Compulsory assignment requirements

| ID | Requirement | Status | Note |
|---|---|---|---|
| CR-01 | Accept an external portrait of a person as the query | **Unmet** | No design in this project |
| CR-02 | Automatically recognise that face in the recording, with an inconclusive state | **Unmet** | The optional two-image study is a different experiment |
| CR-03 | Automatically link the identity to the matching body track | **Unmet** | No design in this project |
| AR-04 | Report earlier and later appearances, including without a visible face | Partial | Only for a manually selected target, and with low development accuracy |
| AR-05 | Masks, source timestamps and clips | Partial | Masks and timestamps exist for manually selected targets; the clip is a hand-assembled demo |

Manual target selection is accepted **only** to test the segmentation component. It does not satisfy CR-01 to CR-03, and no result from it is person-search accuracy.

## Owner's direction (8 December 2026)

- CR-01 to CR-03 remain compulsory. Manual selection is not a substitute, and the assignment may not be claimed complete without them.
- For now, build the shared infrastructure and the supported synthetic-character prototype.
- Keep CR-01 to CR-03 marked unresolved; do not remove them or describe them as implemented.

Phase 2 added decoding, timestamps, a prediction format and an evaluator. None of it recognises anyone, so CR-01 to CR-03 are unchanged. The prediction format records how the target was chosen, and only `manual_prompt` is accepted.

**Phase 3 (9 December 2026):** SAM 2.1 ran from hand-marked boxes (taken from ground truth). Its figures measure segmentation of a chosen subject only. CR-01 to CR-03 are unchanged and **unmet**.

**Photo-search prototype (9 December 2026, `photo-search-results.md`).** A reference portrait now automatically selects a character, links the face to a body without renderer data, and tracks it, **only for computer-generated characters in two development videos, with portraits cropped from the same recording**, and with low accuracy (19 of 36 correct identifications; end-to-end F1 0.24 on all 29 held-back matches; see `final-report.md`).

| ID | State after the prototype |
|---|---|
| CR-01 | Demonstrated for synthetic portraits only; **unmet** for external photographs of people |
| CR-02 | Demonstrated with an inconclusive outcome on synthetic faces; **unmet** and unvalidated on real footage |
| CR-03 | Geometric face-to-body estimate plus tracking, on synthetic video; **unmet** for real footage |

The owner has directed that automatic recognition is compulsory; manual selection is not offered as a substitute.

## What a demonstration may claim

- "Given a subject marked by hand in one frame, the system follows that subject backward and forward and reports masks and timestamps, with these measured errors."

## What it may not claim

- That it finds or recognises a person from a photograph.
- That a track ID identifies anyone.
- That 90-second synthetic clips show performance on hour-long or real recordings.

## Open with the professor

Whether a partial deliverable with CR-01 to CR-03 unmet is acceptable. **Not yet asked.**
