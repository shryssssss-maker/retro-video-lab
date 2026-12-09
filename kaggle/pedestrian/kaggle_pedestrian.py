"""Pedestrian comparison on a Kaggle T4 x2: one arm per GPU.

The notebook cell downloads this repository at a fixed commit and runs this
file. MOTSynth development videos only, from their official host.
Outputs (masks, stats, logs) go to /kaggle/working/pedestrian/.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "kaggle" / "general")]

import remote_zip  # noqa: E402

from retro import dataset  # noqa: E402

ARMS = sys.argv[1].split(",")  # one per GPU
HOURS = float(sys.argv[2])
STARTED = time.time()
LOCAL = ROOT / "data" / "local"
OUT = Path("/kaggle/working/pedestrian")
SAM2 = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
WEIGHTS = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"


def log(message):
    print(f"[{time.time() - STARTED:7.1f}s] {message}", flush=True)


def sh(*command, **extra):
    subprocess.run(command, check=True, **extra)


def fetch_repo(name, repo, commit):
    archive = LOCAL / f"{name}.tar.gz"
    urllib.request.urlretrieve(
        f"https://github.com/{repo}/archive/{commit}.tar.gz", archive
    )
    with tarfile.open(archive) as source:
        source.extractall(LOCAL / "repos" / name, filter="data")


def setup():
    from run import CHECKPOINTS
    from run import ARMS as KNOWN

    LOCAL.mkdir(parents=True, exist_ok=True)
    pip = (sys.executable, "-m", "pip", "install", "-q")
    sh(*pip, "hydra-core==1.3.2", "iopath==0.1.10", "av==19.0.2", "loguru==0.7.3")
    sh(
        *pip,
        "--no-deps",
        "--no-build-isolation",
        f"https://github.com/facebookresearch/sam2/archive/{SAM2}.tar.gz",
        env={**os.environ, "SAM2_BUILD_CUDA": "0"},
    )
    (LOCAL / "repos" / "sam2" / "installed").mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        module, variant = KNOWN[arm]
        adapter = __import__(f"adapters.{module}", fromlist=["x"])
        if adapter.REPO:
            fetch_repo(module, *adapter.REPO)
        name = CHECKPOINTS[variant][0]
        if not (LOCAL / name).exists():
            urllib.request.urlretrieve(WEIGHTS + name, LOCAL / name)
    log("software and weights ready")
    base = "https://motchallenge.net/data/"
    manifest, _ = dataset.load_manifest()
    for record in manifest["splits"]["development"]:
        sequence = record["sequence"]
        video = record["video"]
        wanted = [
            (video["archive"], video["member"],
             dataset.DATA / sequence / "video" / f"{sequence}.mp4"),
            ("MOTSynth_mots_annotations", f"mots_annotations/{sequence}/gt/gt.txt",
             dataset.DATA / sequence / "mots" / "gt.txt"),
        ]
        for archive, member, path in wanted:
            path.parent.mkdir(parents=True, exist_ok=True)
            remote = remote_zip.HttpRangeFile(base + archive + ".zip")
            with zipfile.ZipFile(remote) as listing:
                path.write_bytes(remote.member_bytes(listing.getinfo(member)))
        log(f"video {sequence} ready")


def main():
    setup()
    script = str(ROOT / "scripts" / "pedestrian.py")
    sh(sys.executable, script, "prepare")
    log("clips ready")
    OUT.mkdir(parents=True, exist_ok=True)
    left = HOURS - (time.time() - STARTED) / 3600
    running = []
    for gpu, arm in enumerate(ARMS):
        console = open(OUT / f"console_{arm}.txt", "w")
        running.append(
            (
                arm,
                subprocess.Popen(
                    [sys.executable, script, "run", "--python", sys.executable,
                     "--hours", f"{left:.3f}", arm],
                    cwd=ROOT,
                    stdout=console,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                ),
            )
        )
    produced = ROOT / "artifacts" / "pedestrian"
    seen = set()
    while any(p.poll() is None for _, p in running):
        time.sleep(30)
        for path in produced.rglob("*.zip"):
            if path not in seen:  # keep each finished clip at once
                seen.add(path)
                target = OUT / path.relative_to(produced)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                log(f"saved {path.parent.name}/{path.name}")
    for path in produced.rglob("*"):
        if path.is_file() and path.suffix in (".zip", ".json", ".txt"):
            target = OUT / path.relative_to(produced)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    log(json.dumps({arm: p.returncode for arm, p in running}))


if __name__ == "__main__":
    main()
