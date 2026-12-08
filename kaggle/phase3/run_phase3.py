"""Phase 3 on Kaggle: set up, check, track, and record what it cost.

Usage (from the notebook):
    python run_phase3.py --mode check|full --started EPOCH --limit SECONDS ...

Development sequences only. Everything worth keeping is written under --out as
it happens. The run stops itself before --limit; it installs no PyTorch.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import zipfile
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import remote_zip  # noqa: E402

from retro import dataset, journal, predictions  # noqa: E402
from retro.timing import FrameTime  # noqa: E402

SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM2_URL = f"https://github.com/facebookresearch/sam2/archive/{SAM2_COMMIT}.tar.gz"
CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
    "sam2.1_hiera_base_plus.pt"
)
CHECKPOINT_BYTES = 323_606_802
CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
IMAGE_SIZE = 1024  # image_size in that config
ARCHIVE_URL = "https://motchallenge.net/data/{}.zip"
VIDEO_SHA256 = {  # of the copies checked in Phase 2
    "051": "0d3155f88189ba22b0a842ddc9306b00bdc01d2a398e22b02d7eb481503a7ee2",
    "144": "4b149332c87c8fcf396482c4225576922f5c89a872e67b921b7207764b3dc43a",
}
REPORTED = ("torch", "torchvision", "numpy", "pillow", "av", "hydra-core", "iopath")


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.work = Path(args.work)
        self.out.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.summary = {
            "mode": args.mode,
            "code_commit": args.code_commit,
            "sam2_commit": SAM2_COMMIT,
            "limit_seconds": args.limit,
            "seconds": {},
            "downloads": {},
        }

    def elapsed(self):
        return round(time.time() - self.args.started, 1)

    def log(self, message):
        line = f"[{self.elapsed():7.1f}s] {message}"
        print(line, flush=True)
        with open(self.out / "run.log", "a", encoding="utf-8") as file:
            file.write(line + "\n")

    def save(self):
        self.summary["elapsed_seconds"] = self.elapsed()
        (self.out / "summary.json").write_text(
            json.dumps(self.summary, indent=2) + "\n"
        )

    def timed(self, name, function, *args):
        started = time.perf_counter()
        result = function(*args)
        self.summary["seconds"][name] = round(time.perf_counter() - started, 1)
        self.log(f"{name}: {self.summary['seconds'][name]} s")
        self.save()
        return result


# --- machine ---------------------------------------------------------------


def command(*args):
    try:
        return subprocess.run(
            args, capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def memory():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, rest = line.split(":", 1)
        values[key] = int(rest.split()[0]) * 1024
    return values


def received_bytes():
    """Bytes received on every network interface since boot."""
    total = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, rest = line.split(":", 1)
        if name.strip() != "lo":
            total += int(rest.split()[0])
    return total


def gpu_memory_used():
    """MiB in use on each GPU."""
    text = command(
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
    )
    return [int(value) for value in text.split()] if text else []


def folder_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def machine():
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    return {
        "python": sys.version.split()[0],
        "gpus": command(
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ),
        "nvcc": command(nvcc, "--version"),
        "cpus": os.cpu_count(),
        "ram_total_bytes": memory()["MemTotal"],
        "ram_available_bytes": memory()["MemAvailable"],
    }


def versions():
    found = {}
    for name in REPORTED:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


# --- downloads and installs ------------------------------------------------


def download(url, path):
    started = time.perf_counter()
    digest, size = hashlib.sha256(), 0
    partial = Path(f"{path}.part")
    with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
            digest.update(block)
            size += len(block)
    partial.replace(path)
    return {
        "bytes": size,
        "seconds": round(time.perf_counter() - started, 1),
        "sha256": digest.hexdigest(),
    }


def fetch_video(record, path):
    """One member of a dataset archive, checked against the manifest."""
    started = time.perf_counter()
    video = record["video"]
    remote = remote_zip.HttpRangeFile(ARCHIVE_URL.format(video["archive"]))
    with zipfile.ZipFile(remote) as archive:
        data = remote.member_bytes(archive.getinfo(video["member"]))
    path.write_bytes(data)
    found = dataset.video_identity(path)
    if found != {"bytes": video["bytes"], "crc32": video["zip_crc32"]}:
        raise RuntimeError(f"video {record['sequence']} differs from the manifest")
    digest = hashlib.sha256(data).hexdigest()
    if digest != VIDEO_SHA256.get(record["sequence"]):
        raise RuntimeError(f"video {record['sequence']} differs from the Phase 2 copy")
    return {
        "bytes": remote.transferred,
        "seconds": round(time.perf_counter() - started, 1),
        "sha256": digest,
    }


class Background(threading.Thread):
    def __init__(self, function, *args):
        super().__init__(daemon=True)
        self.function, self.args = function, args
        self.result = self.error = None
        self.start()

    def run(self):
        try:
            self.result = self.function(*self.args)
        except Exception as error:
            self.error = error

    def value(self):
        self.join()
        if self.error:
            raise self.error
        return self.result


def pip(run, arguments, env=None, timeout=300):
    with open(run.out / "pip.log", "a", encoding="utf-8") as log:
        log.write(f"\n$ pip {' '.join(arguments)}  {env or ''}\n")
        log.flush()
        try:
            return (
                subprocess.run(
                    [sys.executable, "-m", "pip", *arguments],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, **(env or {})},
                    timeout=timeout,
                ).returncode
                == 0
            )
        except subprocess.TimeoutExpired:
            log.write("timed out\n")
            return False


def check_torch(before):
    after = versions()
    for name in ("torch", "torchvision"):
        if after[name] != before[name]:
            raise RuntimeError(f"{name} changed from {before[name]} to {after[name]}")
    return after


def install_dependencies(run):
    """SAM 2's two small dependencies and the video decoder. PyTorch is untouched."""
    before = versions()
    wanted = []
    if not importlib.util.find_spec("hydra"):
        wanted.append("hydra-core==1.3.2")
    if not importlib.util.find_spec("iopath"):
        wanted.append("iopath==0.1.10")
    if versions()["av"] != "19.0.2":  # the decoder checked in Phase 2
        wanted.append("av==19.0.2")
    if wanted and not pip(run, ["install", *wanted]):
        raise RuntimeError("dependencies did not install; see pip.log")
    check_torch(before)
    run.summary.update(versions_before=before, installed=wanted)


def install_sam2(run):
    """The pinned SAM 2, with its CUDA extension if it builds."""
    before = run.summary["versions_before"]
    archive = run.work / "sam2.tar.gz"
    run.summary["downloads"]["sam2_source"] = download(SAM2_URL, archive)
    source = ["install", "-v", "--no-deps", "--no-build-isolation", str(archive)]
    built = pip(
        run, source, {"SAM2_BUILD_CUDA": "1", "SAM2_BUILD_ALLOW_ERRORS": "0"}
    )
    if not built and not pip(run, source, {"SAM2_BUILD_CUDA": "0"}):
        raise RuntimeError("SAM 2 did not install; see pip.log")
    extension = (
        subprocess.run(
            [sys.executable, "-c", "import torch; from sam2 import _C"],
            cwd=run.work,
            capture_output=True,
            timeout=120,
        ).returncode
        == 0
    )
    run.summary.update(versions=check_torch(before), cuda_extension=extension)


# --- tracking ----------------------------------------------------------------


def producer(run):
    """What the prediction files record about how they were made."""
    extension = "on" if run.summary["cuda_extension"] else "off"
    return {
        "name": "sam2.1_hiera_base_plus",
        "revision": (
            f"sam2 {SAM2_COMMIT}; weights sha256 "
            f"{run.summary['downloads']['checkpoint']['sha256']}; "
            f"{run.args.precision}; cuda extension {extension}; "
            f"code {run.args.code_commit}"
        ),
    }


def jobs(run, records, videos, checkpoint, ready):
    args = run.args
    common = {
        "manifest": str(dataset.MANIFEST),
        "config": CONFIG,
        "checkpoint": str(checkpoint),
        "image_size": IMAGE_SIZE,
        "wait_for": str(ready),
        "out": str(run.out),
        "deadline": args.started + args.limit - 40,
    }
    if args.mode == "full":
        return [
            {
                **common,
                "name": record["sequence"],
                "sequence": record["sequence"],
                "video": str(videos[record["sequence"]]),
                "frames": dataset.FRAMES,
                "targets": [t["mask_track_id"] for t in record["targets"]],
                "precisions": [args.precision],
                "probe": False,
            }
            for record in records
        ]
    # Check run: two targets at once (one per GPU), then float32 for comparison.
    record = records[0]
    probe = {
        **common,
        "sequence": record["sequence"],
        "video": str(videos[record["sequence"]]),
        "frames": 300,
        "max_forward": 100,
        "max_backward": 50,
        "probe": True,
    }
    ids = [t["mask_track_id"] for t in record["targets"]]
    return [
        {
            **probe,
            "name": "probe_a",
            "targets": ids[:1],
            "precisions": ["float16", "float32"],
        },
        {**probe, "name": "probe_b", "targets": ids[1:2], "precisions": ["float16"]},
    ]


def track(run, queue):
    """Run the jobs, one process per GPU, sampling memory until they finish.

    Runs beside the SAM 2 install, so it leaves the shared summary alone and
    returns what it measured.
    """
    gpus = len(gpu_memory_used())
    if not gpus:
        raise RuntimeError("no GPU visible")
    stop_at = run.args.started + run.args.limit - 10
    free, running, results = list(range(gpus)), {}, {}
    peaks = {"system_ram_used_bytes": 0, "gpu_memory_used_mib": [0] * gpus}
    while queue or running:
        while queue and free:
            job, gpu = queue.pop(0), free.pop(0)
            path = run.work / f"{job['name']}.json"
            path.write_text(json.dumps(job))
            log = open(run.out / f"worker_{job['name']}.log", "w", encoding="utf-8")
            process = subprocess.Popen(
                [sys.executable, str(HERE / "track.py"), str(path)],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=run.work,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": str(gpu),
                    "TQDM_DISABLE": "1",
                },
            )
            running[process] = (job["name"], gpu, log)
            run.log(f"started {job['name']} on GPU {gpu}")
        time.sleep(2)
        state = memory()
        peaks["system_ram_used_bytes"] = max(
            peaks["system_ram_used_bytes"],
            state["MemTotal"] - state["MemAvailable"],
        )
        peaks["gpu_memory_used_mib"] = [
            max(a, b) for a, b in zip(peaks["gpu_memory_used_mib"], gpu_memory_used())
        ]
        for process in list(running):
            if process.poll() is None and time.time() < stop_at:
                continue
            if process.poll() is None:
                process.kill()
                process.wait()
            name, gpu, log = running.pop(process)
            log.close()
            free.append(gpu)
            results[name] = process.returncode
            run.log(f"{name} ended with code {process.returncode}")
        if time.time() >= stop_at and queue:
            run.log(f"time limit: not started {[job['name'] for job in queue]}")
            queue.clear()
    return {"peaks": peaks, "worker_exit_codes": results}


def tell_workers(path, message):
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(message))
    partial.replace(path)


def recover(run, records):
    """Build prediction files for targets whose worker ended before writing one."""
    manifest_sha = dataset.load_manifest()[1]
    recovered = []
    for record in records:
        sequence = record["sequence"]
        times_path = run.out / f"times_{sequence}.json"
        if not times_path.exists():
            continue
        times = json.loads(times_path.read_text())
        base = Fraction(*times["time_base"])
        frames = [
            FrameTime(i, pts, base, t_us, "pts")
            for i, (pts, t_us) in enumerate(times["frames"])
        ]
        for target in record["targets"]:
            name = f"{sequence}_{target['mask_track_id']}"
            made = run.out / f"{name}.jsonl"
            partial = run.out / f"{name}.journal.jsonl"
            if made.exists() or not partial.exists():
                continue
            header = {
                "format": predictions.FORMAT,
                **dataset.expected_header(manifest_sha, record, target),
                "time_base": times["time_base"],
                "target_source": "manual_prompt",
                "producer": run.producer,
            }
            predictions.write(
                made, header, journal.records(frames, journal.read(partial))
            )
            recovered.append(made.name)
    run.summary["recovered_from_journal"] = recovered


def main_steps(run):
    args = run.args
    received = received_bytes()
    disk = shutil.disk_usage(run.work).used
    run.summary["machine"] = machine()
    manifest, digest = dataset.load_manifest()
    run.summary["manifest_sha256"] = digest
    development = manifest["splits"]["development"]
    records = development if args.mode == "full" else development[:1]
    run.save()

    checkpoint = run.work / "sam2.1_hiera_base_plus.pt"
    weights = Background(download, CHECKPOINT_URL, checkpoint)
    videos = {r["sequence"]: run.work / f"{r['sequence']}.mp4" for r in records}
    fetches = {
        r["sequence"]: Background(fetch_video, r, videos[r["sequence"]])
        for r in records
    }
    run.timed("install_dependencies", install_dependencies, run)

    def wait_for_videos():
        for sequence, fetch in fetches.items():
            run.summary["downloads"][f"video_{sequence}"] = fetch.value()

    run.timed("wait_for_videos", wait_for_videos)

    def check_loader():
        done = subprocess.run(
            [
                sys.executable,
                str(HERE / "check_loader.py"),
                str(run.out / "loader_check.json"),
            ],
            cwd=run.work,
            env={**os.environ, "TQDM_DISABLE": "1"},
            capture_output=True,
            text=True,
            timeout=180,
        )
        run.log(done.stdout.strip() or done.stderr.strip()[-2000:])
        if done.returncode:
            raise RuntimeError("frame preparation differs from the official loader")

    # The workers decode their video now, while SAM 2 compiles, then wait.
    ready = run.work / "ready.json"
    ready.unlink(missing_ok=True)
    workers = Background(
        track, run, jobs(run, records, videos, checkpoint, ready)
    )
    run.producer = None
    try:
        run.timed("install_sam2", install_sam2, run)
        got = run.timed("wait_for_checkpoint", weights.value)
        if got["bytes"] != CHECKPOINT_BYTES:
            raise RuntimeError(f"checkpoint is {got['bytes']} bytes")
        run.summary["downloads"]["checkpoint"] = got
        run.timed("loader_check", check_loader)
        run.producer = producer(run)
        tell_workers(ready, {"producer": run.producer})
        run.timed("tracking", workers.value)
    except Exception as error:
        if not ready.exists():
            tell_workers(ready, {"abort": str(error)})
        raise
    finally:
        workers.join()
        run.summary.update(workers.result or {})
        if args.mode == "full" and run.producer:
            recover(run, records)
        run.summary["workers"] = [
            json.loads(path.read_text())
            for path in sorted(run.out.glob("stats_*.json"))
        ]
        run.summary["storage"] = {
            "work_folder_bytes": folder_bytes(run.work),
            "output_folder_bytes": folder_bytes(run.out),
            "disk_used_increase_bytes": shutil.disk_usage(run.work).used - disk,
        }
        run.summary["network_received_bytes"] = received_bytes() - received


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("check", "full"))
    parser.add_argument("--started", required=True, type=float)
    parser.add_argument("--limit", required=True, type=float)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--precision", default="float16")
    parser.add_argument("--out", default="/kaggle/working/phase3")
    parser.add_argument("--work", default="/tmp/phase3")
    run = Run(parser.parse_args())
    try:
        main_steps(run)
        run.summary["completed"] = True
    except Exception:
        run.summary["completed"] = False
        run.summary["error"] = traceback.format_exc()
        run.log(run.summary["error"])
    run.save()
    print(json.dumps(run.summary, indent=2))
    raise SystemExit(0 if run.summary["completed"] else 1)


if __name__ == "__main__":
    main()
