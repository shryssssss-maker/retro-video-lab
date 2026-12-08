"""Run one arm over the prepared videos on one GPU.

Usage: python worker.py JOB.json

An adapter is a module in adapters/ with
    create(repo, checkpoint, variant) -> object with
    track(video, mask) -> iterator of (frame index, bool mask)
for every frame from 0, given the first-frame mask of one object. It reads
frames only through `video`, never the annotations.
"""

import importlib
import json
import sys
import time
import traceback
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "phase3"), str(HERE.parents[1])]

from prepare import PALETTE  # noqa: E402


class Video:
    """One prepared video: JPEG paths, size and a shared resized frame store."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.name = self.folder.name
        self.paths = sorted(self.folder.glob("*.jpg"))
        self.width, self.height = Image.open(self.paths[0]).size
        self._store = None

    def __len__(self):
        return len(self.paths)

    def rgb(self, index):
        return np.array(Image.open(self.paths[index]).convert("RGB"))

    def store(self, size=1024):
        """Frames resized and normalised as SAM 2's JPEG loader does."""
        if self._store is None or self._store.size != size:
            from sam2_frames import FrameStore

            self._store = FrameStore(len(self), size)
            for index in range(len(self)):
                self._store.add(self.rgb(index))
        return self._store


def save_masks(path, masks):
    """One zip per object, written whole so a cut run never leaves half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
        for index, mask in sorted(masks.items()):
            image = Image.fromarray(mask.astype(np.uint8))
            image.putpalette(PALETTE)
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            archive.writestr(f"{index:05d}.png", buffer.getvalue())
    partial.replace(path)


class Gpu:
    """Peak memory, when torch is there."""

    def reset(self):
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def peak(self):
        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available():
            return {}
        return {
            "gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        }


def peak_ram_bytes():
    try:
        import resource
    except ImportError:  # Windows, tests only
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def run(job, adapter=None):
    data, out = Path(job["data"]), Path(job["out"])
    listing = json.loads((data / "videos.json").read_text())["videos"]
    if job.get("videos"):
        listing = [v for v in listing if v["video"] in job["videos"]]
    gpu = Gpu()
    if adapter is None:
        module = importlib.import_module(f"adapters.{job['module']}")
        started = time.time()
        adapter = module.create(job["repo"], job["checkpoint"], job["variant"])
        print(f"model ready in {time.time() - started:.1f} s", flush=True)
    stats = {"arm": job["arm"], "objects": [], "not_run": [], "aborted": None}
    stats_path = out / "stats" / f"{job['arm']}.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        stats["process_peak_ram_bytes"] = peak_ram_bytes()
        stats_path.write_text(json.dumps(stats, indent=1))

    per_frame, failures = None, 0
    for entry in listing:
        video = None
        for object_id in entry["objects"]:
            key = {"video": entry["video"], "set": entry["set"], "object": object_id}
            need = per_frame * entry["frames"] * 1.05 if per_frame else 0
            if stats["aborted"] or time.time() + need > job["deadline"]:
                stats["not_run"].append(
                    {**key, "reason": stats["aborted"] or "time limit"}
                )
                continue
            video = video or Video(data / "frames" / entry["video"])
            prompt = data / "prompts" / entry["video"] / f"{object_id:03d}"
            first = np.array(Image.open(prompt / "00000.png")) > 0
            masks, error = {}, None
            gpu.reset()
            started = time.perf_counter()
            try:
                if getattr(adapter, "uses_store", True):
                    video.store()
                loaded = time.perf_counter()
                for index, mask in adapter.track(video, first):
                    masks[int(index)] = mask
                    if time.time() > job["deadline"]:
                        break
                failures = 0
            except Exception:
                traceback.print_exc()
                error = traceback.format_exc()[-1500:]
                loaded = time.perf_counter()
                failures += 1
                if failures >= 3:  # do not spend quota on a broken integration
                    stats["aborted"] = "three failures in a row"
            seconds = max(time.perf_counter() - loaded, 1e-9)
            row = {
                **key,
                "frames": len(video),
                "frames_done": len(masks),
                "complete": len(masks) == len(video) and error is None,
                "seconds": round(seconds, 3),
                "load_seconds": round(loaded - started, 3),
                "frames_per_second": round(len(masks) / seconds, 3) if masks else None,
                "error": error,
                **gpu.peak(),
            }
            if masks:
                save_masks(
                    out / "preds" / job["arm"] / f"{key['video']}__{object_id}.zip",
                    masks,
                )
                per_frame = seconds / len(masks)
            stats["objects"].append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "error"}), flush=True)
            save()
    save()
    return stats


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
