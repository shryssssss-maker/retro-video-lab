"""Lay out one part of the frozen general-object benchmark.

data/frames/<video>/00000.jpg      what a tracker may read
data/prompts/<video>/<obj>/00000.png   first-frame mask of one chosen object
data/gt/<video>/00000.png          all annotations; only the scorer reads these
data/videos.json                   what was prepared
"""

import json
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import remote_zip  # noqa: E402

MANIFEST = ROOT / "manifests" / "general-vos-v1.json"
DAVIS_URL = (
    "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
)
LVOS_PATTERNS = ("*/valid/valid", "*/*/valid/valid", "*/*/*/valid/valid")
PALETTE = [0, 0, 0, 128, 0, 0, 0, 128, 0, 128, 128, 0, 0, 0, 128, 128, 0, 128]


def save_prompt(annotation, object_id, path):
    """A palette PNG holding one object as value 1."""
    mask = (np.array(Image.open(annotation)) == object_id).astype(np.uint8)
    if not mask.any():
        raise ValueError(f"object {object_id} is empty in {annotation}")
    image = Image.fromarray(mask)
    image.putpalette(PALETTE)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def lvos_root(base="/kaggle/input"):
    for pattern in LVOS_PATTERNS:
        for found in sorted(Path(base).glob(pattern)):
            if (found / "JPEGImages").is_dir():
                return found
    raise FileNotFoundError("the LVOS dataset is not attached")


def add_video(data, name, source, objects, frames, annotations):
    """Copy a video's frames and annotations under the common layout."""
    for kind in ("frames", "gt"):
        (data / kind / name).mkdir(parents=True, exist_ok=True)
    stems = [path.stem for path in frames]
    for index, path in enumerate(frames):
        shutil.copyfile(path, data / "frames" / name / f"{index:05d}.jpg")
    for index, stem in enumerate(stems):
        if stem in annotations:
            shutil.copyfile(annotations[stem], data / "gt" / name / f"{index:05d}.png")
    for object_id in objects:
        prompt = data / "prompts" / name / f"{object_id:03d}" / "00000.png"
        save_prompt(data / "gt" / name / "00000.png", object_id, prompt)
    width, height = Image.open(frames[0]).size
    return {
        "video": name,
        "set": source,
        "objects": objects,
        "frames": len(frames),
        "height": height,
        "width": width,
    }


def fetch_davis(videos, raw):
    """Only the listed sequences, member by member, from the official archive."""
    remote = remote_zip.HttpRangeFile(DAVIS_URL)
    with zipfile.ZipFile(remote) as archive:
        wanted = [
            info
            for info in archive.infolist()
            if not info.is_dir()
            and len(parts := info.filename.split("/")) == 5
            and parts[1] in ("JPEGImages", "Annotations")
            and parts[3] in videos
        ]

    def save(info):
        parts = info.filename.split("/")
        path = raw / parts[1] / parts[3] / parts[4]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(remote.member_bytes(info))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, wanted))
    return remote.transferred


def prepare(data, part="development", sets=("davis", "lvos"), only=None, lvos=None):
    """Build the layout and return a summary. `only` limits the videos."""
    data = Path(data)
    manifest = json.loads(MANIFEST.read_text())[part]
    videos, downloaded = [], 0
    if "davis" in sets and "davis" in manifest:
        entries = [e for e in manifest["davis"] if not only or e["video"] in only]
        raw = data / "davis_raw"
        downloaded = fetch_davis({e["video"] for e in entries}, raw)
        for entry in entries:
            name = entry["video"]
            videos.append(
                add_video(
                    data,
                    name,
                    "davis",
                    [int(i) for i in entry["objects"]],
                    sorted((raw / "JPEGImages" / name).glob("*.jpg")),
                    {p.stem: p for p in (raw / "Annotations" / name).glob("*.png")},
                )
            )
        shutil.rmtree(raw)
    if "lvos" in sets and "lvos" in manifest:
        base = Path(lvos) if lvos else None
        for entry in manifest["lvos"]:
            name = entry["video"]
            if only and name not in only:
                continue
            base = base or lvos_root()
            frames = sorted((base / "JPEGImages" / name).glob("*.jpg"))
            if len(frames) != entry["frames"]:
                raise ValueError(f"{name}: {len(frames)} frames, manifest differs")
            annotations = (base / "Annotations" / name).glob("*.png")
            videos.append(
                add_video(
                    data,
                    name,
                    "lvos",
                    [entry["object"]],
                    frames,
                    {p.stem: p for p in annotations},
                )
            )
    summary = {
        "part": part,
        "videos": videos,
        "objects": sum(len(v["objects"]) for v in videos),
        "object_frames": sum(v["frames"] * len(v["objects"]) for v in videos),
        "davis_bytes_downloaded": downloaded,
    }
    (data / "videos.json").write_text(json.dumps(summary, indent=1))
    return summary
