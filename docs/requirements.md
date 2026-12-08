# Requirement status

**This project is not a completed video-based person-search system.** What can currently be built is a manually prompted segmentation and tracking component.

## Compulsory assignment requirements

| ID | Requirement | Status | Note |
|---|---|---|---|
| CR-01 | Accept an external portrait of a person as the query | **Unmet** | No design in this project |
| CR-02 | Automatically recognise that face in the recording, with an inconclusive state | **Unmet** | The optional two-image study is a different experiment |
| CR-03 | Automatically link the identity to the matching body track | **Unmet** | No design in this project |
| AR-04 | Report earlier and later appearances, including without a visible face | Not built | Demonstrable only for a manually selected target |
| AR-05 | Masks, source timestamps and clips | Not built | Same limit |

Manual target selection is accepted **only** to test the segmentation component. It does not satisfy CR-01 to CR-03, and no result from it is person-search accuracy.

## What a demonstration may claim

- "Given a subject marked by hand in one frame, the system follows that subject backward and forward and reports masks and timestamps, with these measured errors."

## What it may not claim

- That it finds or recognises a person from a photograph.
- That a track ID identifies anyone.
- That 90-second synthetic clips show performance on hour-long or real recordings.

## Open with the professor

Whether a partial deliverable with CR-01 to CR-03 unmet is acceptable. **Not yet asked.**
