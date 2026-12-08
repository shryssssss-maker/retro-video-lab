"""Choose MOTSynth sequences and targets by the rules in docs/evaluation-protocol.md.

Standard library only. Usage: python scripts/select_data.py
Fetches annotation files only (no video) into data/motsynth/, which Git ignores,
and writes manifests/segmentation-v1.json. The manifest holds no timestamps, so
the same inputs give the same bytes.
"""

import hashlib
import json
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_motsynth import FRAMES, HEIGHT, MASK_ID_BASE, check, read_seqinfo
from remote_zip import HttpRangeFile
from retro.masks import area, bounding_box  # check_motsynth sets the import path

SEED = 20261208
FIXED = "051"
A_MIN, A_REF, MARGIN = 100, 1024, 40
TARGETS_PER_SEQUENCE = 3
BASE = "https://motchallenge.net/data/"
ARCHIVES = {"mot": "MOTSynth_mot_annotations", "mots": "MOTSynth_mots_annotations"}
VIDEO_ARCHIVES = ("MOTSynth_1", "MOTSynth_2", "MOTSynth_3")
FILES = {
    "mot/seqinfo.ini": ("mot", "mot_annotations/{}/seqinfo.ini"),
    "mot/gt.txt": ("mot", "mot_annotations/{}/gt/gt.txt"),
    "mots/gt.txt": ("mots", "mots_annotations/{}/gt/gt.txt"),
}
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "motsynth"
MANIFEST = ROOT / "manifests" / "segmentation-v1.json"


def digest(*parts):
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


class Archive:
    """One remote ZIP, opened once; members are cached on disk."""

    def __init__(self, name):
        self.name = name
        self.remote = HttpRangeFile(f"{BASE}{name}.zip", chunk=1 << 10)
        with zipfile.ZipFile(self.remote) as archive:
            self.members = {i.filename: i for i in archive.infolist()}

    def fetch(self, member, target):
        info = self.members[member]
        if target.exists() and zlib.crc32(target.read_bytes()) == info.CRC:
            return
        data = self.remote.member_bytes(info)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(data)
        partial.replace(target)


def reference_frame(areas):
    """Protocol rule for frame k; areas maps 0-based frame to mask area."""
    visible = sorted(f for f, a in areas.items() if a >= A_MIN)
    inner = [f for f in visible[MARGIN:-MARGIN] if areas[f] >= A_REF]
    if not inner:
        return None
    middle = visible[len(visible) // 2]
    return min(inner, key=lambda f: (abs(f - middle), f))


def eligible_targets(sequence, masks):
    """Return (number of mask tracks, eligible targets in seeded order)."""
    tracks = {}
    for frame, objects in masks.items():
        for mask_id, runs in objects.items():
            tracks.setdefault(mask_id, {})[frame - 1] = (area(runs), runs)
    found = []
    for mask_id, frames in tracks.items():
        areas = {f: a for f, (a, _) in frames.items()}
        k = reference_frame(areas)
        if k is None:
            continue
        visible = [f for f, a in areas.items() if a >= A_MIN]
        found.append(
            {
                "box_track_id": mask_id - MASK_ID_BASE,
                "mask_track_id": mask_id,
                "reference_frame": k,
                "prompt_box_xywh": bounding_box(frames[k][1], HEIGHT),
                "reference_mask_area": areas[k],
                "visible_frames": len(visible),
                "visible_before": sum(f < k for f in visible),
                "visible_after": sum(f > k for f in visible),
                "ignore_frames": sum(0 < a < A_MIN for a in areas.values()),
                "absent_frames": FRAMES - len(areas),
            }
        )
    found.sort(key=lambda t: digest(SEED, sequence, t["box_track_id"]))
    return len(tracks), found


class Selector:
    def __init__(self, archives, videos, infos):
        self.archives, self.videos, self.infos = archives, videos, infos
        self.cache = {}
        self.rejected = {}

    def evaluate(self, sequence):
        """Return the manifest record for a sequence, or None if it is rejected."""
        if sequence in self.cache:
            return self.cache[sequence]
        record = self.cache[sequence] = self._evaluate(sequence)
        return record

    def reject(self, sequence, reason):
        self.rejected[sequence] = reason
        print(f"{sequence}: rejected ({reason})", flush=True)

    def _evaluate(self, sequence):
        root = DATA / sequence
        missing = [
            path
            for path, (archive, member) in FILES.items()
            if member.format(sequence) not in self.archives[archive].members
        ]
        if missing or sequence not in self.videos:
            return self.reject(sequence, "missing: " + ", ".join(missing or ["video"]))
        for path, (archive, member) in FILES.items():
            self.archives[archive].fetch(member.format(sequence), root / path)
        # Annotation rules only: selection must not depend on which videos are local.
        failures, stats, (_, _, masks) = check(root, with_video=False)
        if failures:
            return self.reject(sequence, "failed: " + ", ".join(failures))
        tracks, targets = eligible_targets(sequence, masks)
        if not targets:
            return self.reject(sequence, "no eligible target")
        print(f"{sequence}: pass, {len(targets)} of {tracks} tracks eligible", flush=True)
        files = {}
        for path, (_, member) in FILES.items():
            data = (root / path).read_bytes()
            files[path] = {
                "member": member.format(sequence),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        info = self.infos[sequence]
        return {
            "sequence": sequence,
            "weather": info["weather"],
            "is_night": int(info["isNight"]),
            "is_moving": int(info["isMoving"]),
            "time": int(info["time"]),
            "annotation_files": files,
            "video": self.videos[sequence],
            "checks": stats,
            "mask_tracks": tracks,
            "eligible_tracks": len(targets),
            "targets": targets[:TARGETS_PER_SEQUENCE],
        }


def fill(selector, order, used, conditions, notes, split):
    """Take one passing candidate per condition, earliest unused first."""
    chosen = []
    for label, condition in conditions:
        for attempt in (condition, None):
            record = next(
                (
                    r
                    for s in order
                    if s not in used
                    and (attempt is None or attempt(selector.infos[s], chosen))
                    and (r := selector.evaluate(s))
                ),
                None,
            )
            if record:
                break
            notes.append(f"{split}: no candidate for '{label}'; took the next passing one")
        if record is None:
            raise SystemExit(f"{split}: ran out of candidates")
        used.add(record["sequence"])
        chosen.append(record)
    return chosen


def read_all_seqinfo(archive):
    names = sorted(
        m.split("/")[1] for m in archive.members if m.endswith("/seqinfo.ini")
    )

    def one(sequence):
        target = DATA / sequence / "mot" / "seqinfo.ini"
        archive.fetch(FILES["mot/seqinfo.ini"][1].format(sequence), target)
        return sequence, read_seqinfo(target.read_text())

    infos = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for sequence, info in pool.map(one, names):
            infos[sequence] = info
            if len(infos) % 100 == 0:
                print(f"seqinfo {len(infos)}/{len(names)}", flush=True)
    return infos


def main():
    archives = {key: Archive(name) for key, name in ARCHIVES.items()}
    videos = {}
    video_archives = [Archive(name) for name in VIDEO_ARCHIVES]
    for archive in video_archives:
        for member, info in archive.members.items():
            if member.endswith(".mp4"):
                videos[Path(member).stem] = {
                    "archive": archive.name,
                    "member": member,
                    "bytes": info.file_size,
                    "zip_crc32": f"{info.CRC:08x}",
                }
    infos = read_all_seqinfo(archives["mot"])
    static = [s for s, i in infos.items() if i["isMoving"] == "0"]
    order = sorted((s for s in static if s != FIXED), key=lambda s: digest(SEED, s))
    print(f"sequences={len(infos)} static={len(static)}", flush=True)

    selector = Selector(archives, videos, infos)
    any_passing = ("next passing", lambda info, chosen: True)
    held_out = [
        ("night", lambda info, chosen: info["isNight"] == "1"),
        (
            "different weather",
            lambda info, chosen: info["weather"] != chosen[0]["weather"],
        ),
        any_passing,
        any_passing,
    ]
    used, notes = {FIXED}, []
    fixed = selector.evaluate(FIXED)
    if fixed is None:
        raise SystemExit(f"{FIXED} no longer passes")
    splits = {
        "development": [fixed]
        + fill(selector, order, used, [any_passing], notes, "development")
    }
    for name in ("validation", "test"):
        splits[name] = fill(selector, order, used, held_out, notes, name)

    manifest = {
        "protocol_version": "1.0",
        "seed": SEED,
        "dataset": {
            "name": "MOTSynth",
            "licence": "CC BY-NC-SA 3.0",
            "source": "https://motchallenge.net/data/MOTSynth-MOT-CVPR22/",
        },
        "frame_indices": "0-based decoded frames (annotation frame minus 1)",
        "thresholds": {"a_min": A_MIN, "a_ref": A_REF, "margin": MARGIN},
        "listing": {
            "sequences": len(infos),
            "static": len(static),
            "static_night": sum(infos[s]["isNight"] == "1" for s in static),
        },
        "candidate_order": order,
        "rejected": dict(sorted(selector.rejected.items())),
        "notes": notes,
        "splits": splits,
    }
    MANIFEST.parent.mkdir(exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    MANIFEST.write_bytes(text.encode())
    for name, records in splits.items():
        print(name, [r["sequence"] for r in records])
    for archive in [*archives.values(), *video_archives]:
        print(f"transferred_bytes {archive.name}={archive.remote.transferred}")
    print(f"manifest_sha256={hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
