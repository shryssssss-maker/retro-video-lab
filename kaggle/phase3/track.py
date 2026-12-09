"""Track manually prompted targets of one video with SAM 2.1 (one GPU).

Usage: python track.py JOB.json

Each target gets the manifest's box at frame k, then is tracked forward and
backward in one session, as in SAM 2's own demo. No ground truth is read.
"""

import contextlib
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sam2_frames import FrameStore  # noqa: E402

from retro import dataset, journal, predictions  # noqa: E402


def mask_runs(mask):
    """Foreground [start, end) offsets of a height x width mask, column by column."""
    columns = np.flatnonzero(mask.any(axis=0))
    if not columns.size:
        return []
    # Only the columns the mask touches need reading; the rest are empty.
    left, right = int(columns[0]), int(columns[-1]) + 1
    flat = mask[:, left:right].ravel(order="F").astype(np.int8)
    edges = np.flatnonzero(np.diff(flat, prepend=0, append=0))
    return (edges + left * mask.shape[0]).reshape(-1, 2).tolist()


def prompt_box(target):
    """The manifest's [x, y, width, height] as the [x0, y0, x1, y1] SAM 2 takes."""
    x, y, width, height = target["prompt_box_xywh"]
    return [x, y, x + width, y + height]


class Sam2Tracker:
    """The official video predictor, reading frames from a FrameStore."""

    def __init__(self, config, checkpoint):
        import torch
        from sam2 import sam2_video_predictor
        from sam2.build_sam import build_sam2_video_predictor

        self.torch = torch
        self.module = sam2_video_predictor
        # Default settings, including the official post-processing.
        self.predictor = build_sam2_video_predictor(config, checkpoint, device="cuda")
        self.image_size = self.predictor.image_size

    def use_frames(self, store):
        """Make init_state take its frames from the store. Nothing else changes."""

        def load_video_frames(video_path, image_size, **ignored):
            if image_size != store.size:
                raise ValueError("frame store was built for another input size")
            return store, store.height, store.width

        self.module.load_video_frames = load_video_frames

    def track(
        self, box, k, precision, max_forward=None, max_backward=None, points=None
    ):
        """Yield (frame, mask, scores are finite): from k forward, then backward."""
        torch = self.torch
        cast = (
            contextlib.nullcontext()
            if precision == "float32"
            else torch.autocast("cuda", dtype=getattr(torch, precision))
        )
        with torch.inference_mode(), cast:
            state = self.predictor.init_state(
                video_path="frame-store", offload_video_to_cpu=True
            )
            extra = {}
            if points:  # positive points, in addition to the box
                extra["points"] = np.array(points, np.float32)
                extra["labels"] = np.ones(len(points), np.int32)
            self.predictor.add_new_points_or_box(
                state, frame_idx=k, obj_id=1, box=np.array(box, np.float32), **extra
            )
            for reverse, limit in ((False, max_forward), (True, max_backward)):
                for index, _, logits in self.predictor.propagate_in_video(
                    state,
                    start_frame_idx=k,
                    max_frame_num_to_track=limit,
                    reverse=reverse,
                ):
                    if reverse and index == k:
                        continue
                    scores = logits[0, 0]
                    finite = bool(torch.isfinite(scores).all())
                    yield index, (scores > 0.0).cpu().numpy(), finite

    def reset_peak(self):
        self.torch.cuda.reset_peak_memory_stats()

    def peak(self):
        return {
            "gpu_allocated_bytes": self.torch.cuda.max_memory_allocated(),
            "gpu_reserved_bytes": self.torch.cuda.max_memory_reserved(),
        }


def peak_ram_bytes():
    try:
        import resource
    except ImportError:  # Windows, tests only
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def run_unit(tracker, store, target, path, precision, job):
    """Track one target, appending each finished frame to the journal at path."""
    k = target["reference_frame"]
    frames = tracker.track(
        prompt_box(target),
        k,
        precision,
        job.get("max_forward"),
        job.get("max_backward"),
    )
    path.write_text("")
    done = nonfinite = 0
    stopped = False
    tracker.reset_peak()
    started = time.perf_counter()
    first = None
    with open(path, "a", encoding="utf-8", newline="\n") as file:
        for index, mask, finite in frames:
            item = journal.entry(index, mask_runs(mask), store.height, store.width)
            file.write(json.dumps(item, separators=(",", ":")) + "\n")
            file.flush()
            done += 1
            nonfinite += not finite
            if first is None:
                first = time.perf_counter()
            if done % 200 == 0:
                print(f"  {path.name}: {done} frames", flush=True)
            if time.time() > job["deadline"]:
                stopped = True
                break
    frames.close()
    ended = time.perf_counter()
    return {
        "mask_track_id": target["mask_track_id"],
        "reference_frame": k,
        "precision": precision,
        "frames_done": done,
        "stopped_at_time_limit": stopped,
        "frames_with_nonfinite_scores": nonfinite,
        "seconds": round(ended - started, 3),
        "seconds_to_first_frame": None if first is None else round(first - started, 3),
        "seconds_per_frame": (
            None if done < 2 else round((ended - first) / (done - 1), 5)
        ),
        **tracker.peak(),
        "process_peak_ram_bytes": peak_ram_bytes(),
    }


def write_prediction(path, record, target, digest, times, store, entries, producer):
    expected = dataset.expected_header(digest, record, target)
    base = times[0].time_base
    header = {
        "format": predictions.FORMAT,
        **expected,
        "time_base": [base.numerator, base.denominator],
        "target_source": "manual_prompt",
        "producer": producer,
    }
    records = journal.records(times, entries)
    predictions.write(path, header, records)
    predictions.validate(
        header,
        records,
        expected=expected,
        frame_count=len(times),
        height=store.height,
        width=store.width,
    )


def agreement(first, second):
    """How alike two journals of the same target are, frame by frame."""
    from retro import masks

    shared = sorted(set(first) & set(second))
    ious, presence_differs = [], 0
    for frame in shared:
        a, b = first[frame].get("rle"), second[frame].get("rle")
        if (a is None) != (b is None):
            presence_differs += 1
        elif a is not None:
            a = masks.intervals(masks.decode_counts(a))[0]
            b = masks.intervals(masks.decode_counts(b))[0]
            inter = masks.intersection(a, b)
            ious.append(inter / (masks.area(a) + masks.area(b) - inter))
    return {
        "frames_compared": len(shared),
        "presence_differs": presence_differs,
        "frames_with_both_masks": len(ious),
        "mean_iou": round(sum(ious) / len(ious), 5) if ious else None,
        "lowest_iou": round(min(ious), 5) if ious else None,
    }


def wait_for(path, deadline):
    """What the setup process writes once SAM 2 is installed and checked."""
    while not path.exists():
        if time.time() > deadline:
            raise TimeoutError("setup did not finish in time")
        time.sleep(1)
    message = json.loads(path.read_text())
    if "abort" in message:
        raise RuntimeError(f"setup failed: {message['abort']}")
    importlib.invalidate_caches()  # packages installed since this process began
    return message


def run_job(job, make_tracker=Sam2Tracker):
    """Run every target of one job and keep a stats file current.

    Frames are decoded first, so that can happen while SAM 2 is still installing.
    """
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / f"stats_{job['name']}.json"
    stats = {"job": job["name"], "units": [], "skipped": [], "failed": []}

    def save():
        stats_path.write_text(json.dumps(stats, indent=2) + "\n")

    manifest, digest = dataset.load_manifest(job["manifest"])
    _, record = dataset.find_sequence(manifest, job["sequence"])
    targets = {t["mask_track_id"]: t for t in record["targets"]}

    started = time.perf_counter()
    store = FrameStore.from_video(job["video"], job["image_size"], job["frames"])
    stats["frame_load_seconds"] = round(time.perf_counter() - started, 3)
    stats["frame_store_bytes"] = store.data.nbytes

    if job.get("wait_for"):
        job = {**job, **wait_for(Path(job["wait_for"]), job["deadline"])}

    started = time.perf_counter()
    tracker = make_tracker(job["config"], job["checkpoint"])
    stats["model_load_seconds"] = round(time.perf_counter() - started, 3)
    tracker.use_frames(store)  # refuses a store built for another input size
    probe = job["probe"]
    if not probe:
        base = store.times[0].time_base
        (out / f"times_{job['sequence']}.json").write_text(
            json.dumps(
                {
                    "time_base": [base.numerator, base.denominator],
                    "frames": [[t.pts, t.relative_time_us] for t in store.times],
                }
            )
        )
    save()

    per_frame = None  # measured on the previous target; the first always starts
    for precision in job["precisions"]:
        for mask_id in job["targets"]:
            target = targets[mask_id]
            name = f"{job['sequence']}_{mask_id}"
            if probe:
                name = f"probe_{name}_{precision}"
            need = per_frame * len(store) * 1.02 if per_frame and not probe else 0
            if time.time() + need > job["deadline"]:
                stats["skipped"].append(
                    {"mask_track_id": mask_id, "reason": "not enough time left"}
                )
                save()
                continue
            path = out / f"{name}.journal.jsonl"
            print(f"start {name}", flush=True)
            try:
                unit = run_unit(tracker, store, target, path, precision, job)
                if not probe:
                    write_prediction(
                        out / f"{name}.jsonl",
                        record,
                        target,
                        digest,
                        store.times,
                        store,
                        journal.read(path),
                        job["producer"],
                    )
                    unit["prediction_file"] = f"{name}.jsonl"
                    per_frame = unit["seconds_per_frame"] or per_frame
            except Exception:
                traceback.print_exc()
                stats["failed"].append(
                    {
                        "mask_track_id": mask_id,
                        "precision": precision,
                        "error": traceback.format_exc()[-1500:],
                    }
                )
                save()
                continue
            stats["units"].append(unit)
            print(json.dumps(unit), flush=True)
            save()

    if probe and len(job["precisions"]) > 1:
        a, b = job["precisions"][:2]
        stats["precision_agreement"] = [
            {
                "mask_track_id": mask_id,
                "between": [a, b],
                **agreement(
                    journal.read(
                        out / f"probe_{job['sequence']}_{mask_id}_{a}.journal.jsonl"
                    ),
                    journal.read(
                        out / f"probe_{job['sequence']}_{mask_id}_{b}.journal.jsonl"
                    ),
                ),
            }
            for mask_id in job["targets"]
        ]
        save()
    return stats


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    try:
        run_job(job)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
