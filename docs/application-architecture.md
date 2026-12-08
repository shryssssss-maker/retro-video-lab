# Application architecture (prepared, not built)

A later Next.js + FastAPI application around the existing pipeline. The user marks one subject with a box in one frame; a model follows it backward and forward; the application shows predicted masks, appearance times and downloads. It does **not** search for or recognise anyone: CR-01 to CR-03 in `requirements.md` remain unmet.

## Modules

| Part | Role | Status |
|---|---|---|
| Next.js frontend | Upload, pick a frame, draw the box, show progress, appearances and downloads | Not built |
| FastAPI service | Endpoints, job states, files on disk; calls the functions below | Not built |
| `retro/pipeline.py` | `Job`, `Video`, `Tracker`, validation, prediction file, appearances | Built, standard library only |
| `retro/export.py` | `probe`, annotated MP4, one clip per appearance, CSV | Built, PyAV, NumPy, Pillow |
| Model adapter | A `Tracker` around one segmentation model | Not built |

Reused unchanged: `media.py` (accepted input, streaming decode), `timing.py`, `masks.py`, `journal.py`, `predictions.py` (`retro-predictions/1`), `dataset.video_identity`.

## Data flow

```
upload -> export.probe -> Video
box + frame -> Job -> pipeline.validate_job
Job + Video -> Tracker.track -> journal (one line per frame)
journal -> pipeline.finish -> <job_id>.jsonl
<job_id>.jsonl + source video -> export.export -> annotated.mp4, clip_NNN.mp4, appearances.csv
```

## Interfaces

- `Job(job_id, reference_frame, box=(x, y, width, height), target_id=1)`; `to_dict` and `from_dict` give its JSON form. It holds no paths, so the same description works on any machine.
- `Tracker`: `name`, `revision`, and `track(job, video)` yielding `(frame, runs)`. **This is the only point that changes when the model is swapped.** The application reads only the journal and the prediction file.
- `pipeline.run(job, video, tracker, folder)` tracks and finishes in one process. For a remote run, write the journal there and call `pipeline.finish(...)` here.
- `pipeline.appearances(records, reference_frame)`: unbroken stretches of predicted masks, with the source PTS and microseconds of the first and last frame.
- `export.export(video_path, prediction_path, folder)`.

Prediction files from the application follow the existing format. `sequence` is the job ID, `mask_track_id` is the job's `target_id`, and `manifest_sha256` is a hash of the job and video identity (there is no manifest). `target_source` is always `manual_prompt`.

An adapter for SAM 2.1 would wrap `Sam2Tracker` in `kaggle/phase3/track.py`: build a `FrameStore`, turn the box into `[x0, y0, x1, y1]` as `prompt_box` does, and turn each mask into runs with `mask_runs`. The adapters in `kaggle/general/` do not fit yet: they start from a first-frame mask and go forward only.

## API (planned)

| Method and path | Does |
|---|---|
| `POST /videos` | Upload an MP4, probe it; returns ID, size, frame count |
| `GET /videos/{id}/frames/{n}` | One frame as JPEG, for drawing the box |
| `POST /jobs` | `{video_id, reference_frame, box}`; `JobError` text returned as 422 |
| `GET /jobs/{id}` | State, error message, counts of frames by status |
| `POST /jobs/{id}/result` | Upload a journal and producer from a remote run |
| `GET /jobs/{id}/appearances` | The appearance list |
| `GET /jobs/{id}/files/{name}` | `annotated.mp4`, a clip, the CSV or the prediction file |
| `POST /jobs/{id}/cancel` | Stop a job that has not finished |
| `DELETE /videos/{id}` | Remove the video and everything made from it |

## Job states

```
queued -> tracking -> exporting -> done
queued | tracking | exporting -> failed | cancelled
```

- With a remote model, `tracking` means "waiting for the journal".
- A partial journal may still be exported; the job is `done` and must show how many frames are `not_processed`. A gap between appearances is not proof that the subject was absent.

## Where things run

- **Laptop (CPU):** frontend, API, probing, validation, finishing, export.
- **Kaggle (GPU):** the tracker only. It needs the video and the job JSON, and returns the journal. Transfer and launch are manual and need the owner's approval each time; the application must not push notebooks or send a user's video anywhere by itself.

## Not built

- Frontend, API server, job queue, storage, authentication.
- Any model adapter or automatic Kaggle transfer.
- Portrait query, face recognition, identity-to-body linking.
- Several subjects per job, merging short gaps, sound in outputs, inputs other than a single-stream unrotated MP4.

## Cost to keep in mind

Export decodes the source twice (probe, then drawing) and re-encodes it. On one 90-second 1080p development video it took about 68 s on the laptop (one run). An API should run it outside the request.
