"""Lay out one part of the frozen general-object benchmark.

data/frames/<video>/00000.jpg      what a tracker may read
data/prompts/<video>/<obj>/00000.png   first-frame mask of one chosen object
data/gt/<video>/00000.png          all annotations; only the scorer reads these
data/videos.json                   what was prepared
"""

import json
import os
import shutil
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests" / "general-vos-v1.json"
CHECKSUMS = ROOT / "manifests" / "davis-crc.json"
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


def download_archive(path, attempts=3, wait=20, limit=420):
    """The whole official archive over one connection, within `limit` seconds.

    Fetching its members one request at a time made the host stop answering.
    """
    partial = Path(f"{path}.part")
    end = time.time() + limit
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(DAVIS_URL, timeout=60) as response:
                with open(partial, "wb") as file:
                    while block := response.read(1 << 20):
                        file.write(block)
                        if time.time() > end:
                            raise TimeoutError("DAVIS download is too slow")
            partial.replace(path)
            return path.stat().st_size
        except OSError:
            if attempt == attempts or time.time() > end:
                raise
            time.sleep(wait)


def mirror_root(base="/kaggle/input"):
    """An attached or local copy of DAVIS, if there is one."""
    if os.environ.get("DAVIS_ROOT"):
        return Path(os.environ["DAVIS_ROOT"])
    for depth in range(1, 7):
        for found in sorted(Path(base).glob("/".join(["*"] * depth))):
            if found.name == "480p" and found.parent.name == "JPEGImages":
                return found.parent.parent
    return None


def copy_mirror(videos, root, raw, checksums=CHECKSUMS):
    """Copy the sequences, accepting only files identical to the official ones."""
    expected = json.loads(Path(checksums).read_text())
    wanted = {k: v for k, v in expected.items() if k.split("/")[1] in videos}
    for name, (size, crc) in wanted.items():
        kind, video, file = name.split("/")
        data = (root / kind / "480p" / video / file).read_bytes()
        if len(data) != size or f"{zlib.crc32(data):08x}" != crc:
            raise OSError(f"mirror file differs from the official archive: {name}")
        path = raw / kind / video / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return len(wanted)


def fetch_davis(videos, raw, mirror=None):
    """Use a checked attached copy, else download the official archive."""
    raw.mkdir(parents=True, exist_ok=True)
    mirror = mirror or mirror_root()
    if mirror is not None:
        try:
            copy_mirror(videos, mirror, raw)
            return 0
        except OSError as error:
            print(f"attached DAVIS copy not used: {error}", flush=True)
    archive_path = raw / "davis.zip"
    downloaded = download_archive(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            parts = info.filename.split("/")
            if (
                info.is_dir()
                or len(parts) != 5
                or parts[1] not in ("JPEGImages", "Annotations")
                or parts[3] not in videos
            ):
                continue
            path = raw / parts[1] / parts[3] / parts[4]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(info))
    archive_path.unlink()
    return downloaded


def prepare(data, part="development", sets=("davis", "lvos"), only=None, lvos=None):
    """Build the layout and return a summary. `only` limits the videos."""
    data = Path(data)
    manifest = json.loads(MANIFEST.read_text())[part]
    videos, downloaded, davis_error = [], 0, None
    if "davis" in sets and "davis" in manifest:
        entries = [e for e in manifest["davis"] if not only or e["video"] in only]
        raw = data / "davis_raw"
        try:
            downloaded = fetch_davis({e["video"] for e in entries}, raw)
        except OSError as error:
            if "lvos" not in sets:
                raise
            davis_error, entries = repr(error), []  # still run the other set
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
        shutil.rmtree(raw, ignore_errors=True)
    if "lvos" in sets and "lvos" in manifest:
        base = Path(lvos) if lvos else None
        for entry in manifest["lvos"]:
            name = entry["video"]
            if only and name not in only:
                continue
            base = base or lvos_root()
            frames = sorted((base / "JPEGImages" / name).glob("*.jpg"))
            # The manifest holds LVOS's `frame_nums`, which is one less than the
            # number of frames in the object's range. All frames are processed.
            if len(frames) not in (entry["frames"], entry["frames"] + 1):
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
        "davis_error": davis_error,
    }
    (data / "videos.json").write_text(json.dumps(summary, indent=1))
    return summary
