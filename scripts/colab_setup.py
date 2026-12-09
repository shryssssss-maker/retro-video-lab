"""Prepare a Colab GPU runtime for the pedestrian comparison (SAM 2.1 Large).

Run with:  colab exec -s NAME -f scripts/colab_setup.py
Fetches this repository, installs the pinned SAM 2 without touching PyTorch,
gets the weights and the two MOTSynth development videos with annotations from
their official hosts, and checks them against the manifest.
"""

import hashlib
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path("/content/retro-video-lab")
SAM2 = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
WEIGHTS = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"


def sh(*command):
    subprocess.run(command, check=True)


if not REPO.exists():
    sh(
        "git",
        "clone",
        "-q",
        "--branch",
        "phase-3-sam2",
        "https://github.com/shryssssss-maker/retro-video-lab",
        str(REPO),
    )
sh("git", "-C", str(REPO), "pull", "-q")
sh(sys.executable, "-m", "pip", "install", "-q", "hydra-core==1.3.2",
   "iopath==0.1.10", "av==19.0.2")
sh("bash", "-c",
   "SAM2_BUILD_CUDA=0 pip install -q --no-deps --no-build-isolation "
   f"https://github.com/facebookresearch/sam2/archive/{SAM2}.tar.gz")

sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import remote_zip  # noqa: E402

from retro import dataset  # noqa: E402

weights = REPO / "data" / "local"
weights.mkdir(parents=True, exist_ok=True)
name = "sam2.1_hiera_large.pt"
if not (weights / name).exists():
    urllib.request.urlretrieve(WEIGHTS + name, weights / name)

BASE = "https://motchallenge.net/data/"
manifest, _ = dataset.load_manifest()
for record in manifest["splits"]["development"]:
    sequence = record["sequence"]
    video = record["video"]
    wanted = [
        (video["archive"], video["member"], dataset.DATA / sequence / "video"
         / f"{sequence}.mp4"),
        ("MOTSynth_mots_annotations", f"mots_annotations/{sequence}/gt/gt.txt",
         dataset.DATA / sequence / "mots" / "gt.txt"),
    ]
    for archive, member, path in wanted:
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        remote = remote_zip.HttpRangeFile(BASE + archive + ".zip")
        with zipfile.ZipFile(remote) as listing:
            path.write_bytes(remote.member_bytes(listing.getinfo(member)))
    dataset.load_ground_truth(record)  # checks the annotation checksum
    found = dataset.video_identity(dataset.DATA / sequence / "video" / f"{sequence}.mp4")
    assert found == {"bytes": video["bytes"], "crc32": video["zip_crc32"]}
    print("ready", sequence, flush=True)
digest = hashlib.sha256((weights / name).read_bytes()).hexdigest()
print(json.dumps({"weights_sha256": digest, "setup": "done"}))
