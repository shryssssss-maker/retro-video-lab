"""One Kaggle session of the general-object experiments.

Usage: python run.py CONFIG.json --started EPOCH --code-commit SHA

CONFIG: {"part": "development"|"held_out", "sets": ["davis", "lvos"],
         "lanes": [[task, ...], [task, ...]], "limit": seconds, "only": null}
A lane is the list of tasks one GPU runs in turn. A task is an arm name or
"official" (Meta's tools/vos_inference.py on the DAVIS videos, unmodified).
Every task is its own process; one failing does not stop the others.
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "phase3"), str(ROOT)]

import numpy as np  # noqa: E402
import run_phase3 as common  # noqa: E402
from PIL import Image  # noqa: E402

SAM2_COMMIT = common.SAM2_COMMIT
BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
CHECKPOINTS = {
    "bplus": ("sam2.1_hiera_base_plus.pt", 323_606_802),
    "large": ("sam2.1_hiera_large.pt", 898_083_611),
}
ARMS = {  # arm: (adapter module, checkpoint variant)
    "sam2_bplus": ("sam2_official", "bplus"),
    "sam2_large": ("sam2_official", "large"),
    "dam4sam": ("dam4sam", "bplus"),
    "samurai": ("samurai", "bplus"),
    "sam2long": ("sam2long", "bplus"),
}


def unpack(url, folder, summary, name):
    archive = folder / f"{name}.tar.gz"
    summary["downloads"][name] = common.download(url, archive)
    with tarfile.open(archive) as source:
        source.extractall(folder / name, filter="data")
    return next((folder / name).iterdir())


class Session:
    def __init__(self, args):
        self.args = args
        self.config = json.loads(Path(args.config).read_text())
        self.out = Path(args.out)
        self.work = Path(args.work)
        self.out.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.deadline = args.started + self.config["limit"]
        self.summary = {
            "config": self.config,
            "code_commit": args.code_commit,
            "sam2_commit": SAM2_COMMIT,
            "seconds": {},
            "downloads": {},
            "tasks": {},
        }
        self.lock = threading.Lock()

    def log(self, message):
        line = f"[{time.time() - self.args.started:7.1f}s] {message}"
        print(line, flush=True)
        with self.lock, open(self.out / "run.log", "a", encoding="utf-8") as file:
            file.write(line + "\n")

    def save(self):
        with self.lock:
            self.summary["elapsed_seconds"] = round(time.time() - self.args.started)
            text = json.dumps(self.summary, indent=1, default=str)
            (self.out / "summary.json").write_text(text)

    def timed(self, name, function, *args):
        started = time.time()
        result = function(*args)
        self.summary["seconds"][name] = round(time.time() - started, 1)
        self.log(f"{name}: {self.summary['seconds'][name]} s")
        self.save()
        return result

    @property
    def tasks(self):
        return [task for lane in self.config["lanes"] for task in lane]

    def setup(self):
        before = common.versions()
        wanted = []
        if before["hydra-core"] is None:
            wanted.append("hydra-core==1.3.2")
        if before["iopath"] is None:
            wanted.append("iopath==0.1.10")
        self.adapters = {}
        for arm in self.tasks:
            if arm in ARMS:
                try:
                    module = importlib.import_module(f"adapters.{ARMS[arm][0]}")
                    self.adapters[arm] = module
                    wanted += [p for p in module.PIP if p not in wanted]
                except Exception:
                    self.summary["tasks"][arm] = {"error": traceback.format_exc()}
        if wanted and not common.pip(self, ["install", *wanted]):
            raise RuntimeError("dependencies did not install; see pip.log")
        # The official package. No CUDA extension: post-processing is off.
        url = common.SAM2_URL
        self.sam2_source = unpack(url, self.work, self.summary, "sam2_source")
        if not common.pip(
            self,
            ["install", "--no-deps", "--no-build-isolation", str(self.sam2_source)],
            {"SAM2_BUILD_CUDA": "0"},
        ):
            raise RuntimeError("SAM 2 did not install; see pip.log")
        common.check_torch(before)
        self.summary["versions"] = common.versions()
        self.summary["installed"] = wanted

    def checkpoints(self):
        needed = {ARMS[t][1] for t in self.tasks if t in ARMS}
        if "official" in self.tasks:
            needed.add("bplus")
        self.weights = {}
        for variant in sorted(needed):
            name, size = CHECKPOINTS[variant]
            got = common.download(BASE_URL + name, self.work / name)
            if got["bytes"] != size:
                raise RuntimeError(f"{name} is {got['bytes']} bytes")
            self.summary["downloads"][name] = got
            self.weights[variant] = self.work / name

    def repositories(self):
        self.repos = {}
        for arm, module in list(self.adapters.items()):
            if not module.REPO:
                continue
            repo, commit = module.REPO
            try:
                url = f"https://github.com/{repo}/archive/{commit}.tar.gz"
                self.repos[arm] = unpack(url, self.work, self.summary, arm)
            except Exception:
                self.summary["tasks"][arm] = {"error": traceback.format_exc()}
                del self.adapters[arm]

    def data(self):
        from prepare import prepare

        self.data_folder = self.work / "data"
        summary = prepare(
            self.data_folder,
            self.config["part"],
            tuple(self.config["sets"]),
            self.config.get("only"),
        )
        self.summary["data"] = {k: v for k, v in summary.items() if k != "videos"}
        self.videos = summary["videos"]

    def process(self, task, gpu, command, env=None):
        with open(self.out / f"log_{task}.txt", "w", encoding="utf-8") as log:
            child = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=self.work,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": str(gpu),
                    "TQDM_DISABLE": "1",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    **(env or {}),
                },
            )
            try:
                return child.wait(timeout=max(self.deadline - time.time(), 1))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                return "time limit"

    def arm(self, arm, gpu):
        module, variant = ARMS[arm]
        adapter = self.adapters[arm]
        repo = self.repos.get(arm)
        job = {
            "arm": arm,
            "module": module,
            "variant": variant,
            "repo": str(repo) if repo else None,
            "checkpoint": str(self.weights[variant]),
            "data": str(self.data_folder),
            "out": str(self.out),
            "deadline": self.deadline - 60,
        }
        path = self.work / f"job_{arm}.json"
        path.write_text(json.dumps(job))
        env = {"PRECISION": self.config.get("precision", "float16")}
        if repo:
            env["PYTHONPATH"] = str(repo / getattr(adapter, "PYTHONPATH", ""))
        return self.process(
            arm, gpu, [sys.executable, str(HERE / "worker.py"), str(path)], env
        )

    def official(self, gpu):
        """Meta's script as shipped (bfloat16 autocast, official frame loader)."""
        from worker import save_masks

        davis = [v for v in self.videos if v["set"] == "davis"]
        listing = self.work / "davis_list.txt"
        listing.write_text("".join(f"{v['video']}\n" for v in davis))
        predicted = self.work / "official_out"
        started = time.time()
        code = self.process(
            "official",
            gpu,
            [
                sys.executable,
                str(self.sam2_source / "tools" / "vos_inference.py"),
                "--sam2_cfg",
                "configs/sam2.1/sam2.1_hiera_b+.yaml",
                "--sam2_checkpoint",
                str(self.weights["bplus"]),
                "--base_video_dir",
                str(self.data_folder / "frames"),
                "--input_mask_dir",
                str(self.data_folder / "prompts"),
                "--video_list_file",
                str(listing),
                "--output_mask_dir",
                str(predicted),
                "--per_obj_png_file",
            ],
        )
        for video in davis:
            for object_id in video["objects"]:
                folder = predicted / video["video"] / f"{object_id:03d}"
                masks = {
                    int(p.stem): np.array(Image.open(p)) > 0
                    for p in folder.glob("*.png")
                }
                if masks:
                    name = f"{video['video']}__{object_id}.zip"
                    save_masks(self.out / "preds" / "official" / name, masks)
        self.summary["seconds"]["official_script"] = round(time.time() - started, 1)
        return code

    def outcome(self, task):
        """How many objects an arm finished, and its first error, for the log."""
        path = self.out / "stats" / f"{task}.json"
        if not path.exists():
            return {}
        rows = json.loads(path.read_text())["objects"]
        errors = [r["error"] for r in rows if r["error"]]
        return {
            "complete_objects": sum(r["complete"] for r in rows),
            "failed_objects": len(errors),
            "first_error": errors[0].strip().splitlines()[-1] if errors else None,
        }

    def lane(self, gpu, tasks):
        for task in tasks:
            if time.time() > self.deadline - 120:
                self.summary["tasks"][task] = {"error": "not started: time limit"}
                continue
            if task in ARMS and task not in self.adapters:
                continue  # its error is already recorded
            self.log(f"start {task} on GPU {gpu}")
            started = time.time()
            try:
                code = self.official(gpu) if task == "official" else self.arm(task, gpu)
                result = {"exit": code}
            except Exception:
                result = {"error": traceback.format_exc()}
            result["seconds"] = round(time.time() - started, 1)
            result.update(self.outcome(task))
            self.summary["tasks"][task] = result
            self.log(f"{task} ended: {result}")
            self.save()

    def monitor(self, stop, peaks):
        while not stop.wait(3):
            state = common.memory()
            used = state["MemTotal"] - state["MemAvailable"]
            peaks["system_ram_used_bytes"] = max(peaks["system_ram_used_bytes"], used)
            now = common.gpu_memory_used()
            old = peaks["gpu_memory_used_mib"] or [0] * len(now)
            peaks["gpu_memory_used_mib"] = [max(a, b) for a, b in zip(old, now)]

    def execute(self):
        self.summary["machine"] = common.machine()
        received = common.received_bytes()
        gpus = len(common.gpu_memory_used())
        if not gpus:
            raise RuntimeError("no GPU visible")
        self.timed("setup", self.setup)
        self.timed("checkpoints", self.checkpoints)
        self.timed("repositories", self.repositories)
        self.timed("data", self.data)

        lanes = self.config["lanes"]
        if gpus < len(lanes):
            lanes = [[task for lane in lanes for task in lane]]
        stop_scoring = self.work / "stop_scoring"
        utils = self.sam2_source / "sav_dataset" / "utils"
        scorer_log = open(self.out / "log_score.txt", "w", encoding="utf-8")
        scorer = subprocess.Popen(
            [
                sys.executable,
                str(HERE / "score.py"),
                str(self.data_folder),
                str(self.out),
                str(utils),
                "--watch",
                str(stop_scoring),
            ],
            stdout=scorer_log,
            stderr=subprocess.STDOUT,
        )
        peaks = {"system_ram_used_bytes": 0, "gpu_memory_used_mib": []}
        stop = threading.Event()
        watcher = threading.Thread(target=self.monitor, args=(stop, peaks))
        watcher.start()
        try:
            threads = [
                threading.Thread(target=self.lane, args=(gpu, tasks))
                for gpu, tasks in enumerate(lanes)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            stop.set()
            watcher.join()
            stop_scoring.write_text("done")
            try:
                scorer.wait(timeout=420)
            except subprocess.TimeoutExpired:
                scorer.kill()
                self.log("scoring did not finish")
            scorer_log.close()
            self.summary["peaks"] = peaks
            self.summary["network_received_bytes"] = common.received_bytes() - received
            self.summary["disk_free_bytes"] = shutil.disk_usage(self.work).free


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--started", required=True, type=float)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--out", default="/kaggle/working/general")
    parser.add_argument("--work", default="/tmp/general")
    session = Session(parser.parse_args())
    try:
        session.execute()
        session.summary["completed"] = True
    except Exception:
        session.summary["completed"] = False
        session.summary["error"] = traceback.format_exc()
        session.log(session.summary["error"])
    session.save()
    print(json.dumps(session.summary, indent=1, default=str))


if __name__ == "__main__":
    main()
