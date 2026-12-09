"""Compare the five trackers on the frozen MOTSynth development targets.

Usage: python scripts/pedestrian.py prepare
       python scripts/pedestrian.py run --python GPU_PYTHON [--hours H] ARM...
       python scripts/pedestrian.py merge-and-score [ARM...]

The trackers only go forward from a first-frame mask, so each target gets two
clips: frames k..end and frames k..0. Every arm reads the same JPEGs and the
same prompt, the ground-truth mask at k (standing in for an operator's mark).
Only the development split is read.

data/local/pedestrian/   decoded frames and the layout worker.py reads
artifacts/pedestrian/    masks, prediction files, reports and summary.json
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "data" / "local"
WORK = LOCAL / "pedestrian"
OUT = ROOT / "artifacts" / "pedestrian"
sys.path[:0] = [str(ROOT / "kaggle" / "general"), str(ROOT)]

from prepare import PALETTE  # noqa: E402
from run import ARMS, CHECKPOINTS, SAM2_COMMIT  # noqa: E402

from retro import dataset, journal, predictions  # noqa: E402
from retro.timing import FrameTime  # noqa: E402

SPLIT = "development"
PRECISION = "bfloat16"
JPEG_QUALITY = 95


def clip_sources(reference, frames):
    """{direction: source frame of each clip frame}; both start at the prompt."""
    return {
        "fwd": range(reference, frames),
        "bwd": range(reference, -1, -1),
    }


def clip_name(sequence, mask_track_id, direction):
    return f"{sequence}_{mask_track_id}_{direction}"


def development(manifest_path):
    """(manifest SHA-256, development records)."""
    manifest, digest = dataset.load_manifest(manifest_path)
    return digest, manifest["splits"][SPLIT]


def runs_to_mask(runs, height, width):
    flat = np.zeros(height * width, bool)
    for start, end in runs:
        flat[start:end] = True
    return flat.reshape((height, width), order="F")


def mask_to_runs(mask):
    flat = np.concatenate(([False], np.asarray(mask, bool).ravel(order="F"), [False]))
    edges = np.flatnonzero(flat[1:] != flat[:-1]).tolist()
    return list(zip(edges[::2], edges[1::2]))


def video_frames(path):
    try:
        import av  # noqa: F401
    except ImportError:  # the borrowed GPU python takes PyAV from the extras
        sys.path.append(str(LOCAL / "extras"))
    from retro import media

    return media.frames(path)


def decode(record, data, work):
    """Decode one video to JPEGs, once. Returns the folder and the timestamps."""
    sequence = record["sequence"]
    folder = work / "decoded" / sequence
    done = work / "decoded" / f"{sequence}.json"
    video = Path(data) / sequence / "video" / f"{sequence}.mp4"
    expected = {
        "bytes": record["video"]["bytes"],
        "crc32": record["video"]["zip_crc32"],
    }
    if dataset.video_identity(video) != expected:
        raise ValueError(f"{video} differs from the manifest")
    if done.exists():
        times = json.loads(done.read_text())
        if times["video"] == expected:
            return folder, times
    folder.mkdir(parents=True, exist_ok=True)
    rows, base = [], None
    for stamp, frame in video_frames(video):
        image = Image.fromarray(frame.to_ndarray(format="rgb24"))
        image.save(folder / f"{stamp.frame_index:05d}.jpg", quality=JPEG_QUALITY)
        rows.append([stamp.pts, stamp.relative_time_us])
        base = stamp.time_base
    if len(rows) != dataset.FRAMES:
        raise ValueError(f"{video}: {len(rows)} frames, expected {dataset.FRAMES}")
    times = {
        "video": expected,
        "time_base": [base.numerator, base.denominator],
        "frames": rows,
    }
    done.write_text(json.dumps(times))
    return folder, times


def link(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def prepare_clips(manifest_path=dataset.MANIFEST, data=dataset.DATA, work=WORK):
    work = Path(work)
    _, records = development(manifest_path)
    layout = work / "data"
    shutil.rmtree(layout, ignore_errors=True)
    layout.mkdir(parents=True)
    listing = []
    for record in records:
        sequence = record["sequence"]
        truth = dataset.load_ground_truth(record, data)
        folder, times = decode(record, data, work)
        (layout / f"times_{sequence}.json").write_text(json.dumps(times))
        for target in record["targets"]:
            mask_id, reference = target["mask_track_id"], target["reference_frame"]
            mask = runs_to_mask(
                truth[reference][mask_id], dataset.HEIGHT, dataset.WIDTH
            )
            prompt = Image.fromarray(mask.astype(np.uint8))
            prompt.putpalette(PALETTE)
            for direction, sources in clip_sources(reference, dataset.FRAMES).items():
                name = clip_name(sequence, mask_id, direction)
                frames = layout / "frames" / name
                frames.mkdir(parents=True)
                for index, source in enumerate(sources):
                    link(folder / f"{source:05d}.jpg", frames / f"{index:05d}.jpg")
                path = layout / "prompts" / name / "001" / "00000.png"
                path.parent.mkdir(parents=True)
                prompt.save(path)
                listing.append(
                    {
                        "video": name,
                        "set": "pedestrian",
                        "objects": [1],
                        "frames": len(sources),
                        "height": dataset.HEIGHT,
                        "width": dataset.WIDTH,
                    }
                )
    (layout / "videos.json").write_text(json.dumps({"videos": listing}, indent=1))
    return listing


def source(name):
    return next((LOCAL / "repos" / name).iterdir())


def run_arms(python, arms, hours=12, work=WORK, out=OUT):
    """Run each arm with worker.py, as scripts/run_local.py does."""
    data, out = Path(work) / "data", Path(out)
    if not (data / "videos.json").exists():
        raise SystemExit("run `prepare` first")
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for arm in arms:
        module, variant = ARMS[arm]
        adapter = importlib.import_module(f"adapters.{module}")
        repo = source(module) if adapter.REPO else None
        checkpoint = LOCAL / CHECKPOINTS[variant][0]
        if not checkpoint.exists():
            raise SystemExit(f"missing checkpoint {checkpoint}")
        for old in (out / "preds" / arm).glob("*.zip"):
            old.unlink()  # never merge masks left by an earlier run
        (out / "stats" / f"{arm}.json").unlink(missing_ok=True)
        job = {
            "arm": arm,
            "module": module,
            "variant": variant,
            "repo": str(repo) if repo else None,
            "checkpoint": str(checkpoint),
            "data": str(data),
            "out": str(out),
            "deadline": time.time() + hours * 3600,
        }
        path = out / f"job_{arm}.json"
        path.write_text(json.dumps(job))
        packages = repo / adapter.PYTHONPATH if repo else source("sam2")
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(packages), str(LOCAL / "extras")]),
            "PRECISION": PRECISION,
            "TQDM_DISABLE": "1",
        }
        if os.name == "nt":  # Windows cannot reopen the previous clip's mapping
            env.pop("FRAME_FILE", None)
        started = time.time()
        with open(out / f"log_{arm}.txt", "w", encoding="utf-8") as log:
            code = subprocess.run(
                [python, str(ROOT / "kaggle" / "general" / "worker.py"), str(path)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=out,
            ).returncode
        stats = out / "stats" / f"{arm}.json"
        rows = json.loads(stats.read_text())["objects"] if stats.exists() else []
        complete = sum(r["complete"] for r in rows)
        clips = len(json.loads((data / "videos.json").read_text())["videos"])
        print(
            f"{arm}: exit {code}, {complete}/{clips} clips complete, "
            f"{time.time() - started:.0f} s (log_{arm}.txt)",
            flush=True,
        )
        if code or complete != clips:
            failed.append(arm)
    return failed


def clip_entries(path, sources, height, width):
    """{source frame: journal entry} from one worker zip; {} if there is none."""
    found = {}
    if not path.exists():
        return found
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            frame = sources[int(Path(name).stem)]
            mask = np.array(Image.open(BytesIO(archive.read(name)))) > 0
            if mask.shape != (height, width):
                raise ValueError(f"{path}: mask is {mask.shape}")
            found[frame] = journal.entry(frame, mask_to_runs(mask), height, width)
    return found


def producer(arm):
    module, variant = ARMS[arm]
    repo = importlib.import_module(f"adapters.{module}").REPO
    commit = repo[1] if repo else SAM2_COMMIT
    return {
        "name": arm,
        "revision": f"{module} {commit[:8]}; {CHECKPOINTS[variant][0]}; {PRECISION}; "
        "forward and backward clips from the reference frame",
    }


def merge(arm, record, target, digest, work, out):
    """Write one prediction file from the two clips of a target."""
    sequence = record["sequence"]
    mask_id, reference = target["mask_track_id"], target["reference_frame"]
    times = json.loads((work / "data" / f"times_{sequence}.json").read_text())
    entries = {}
    clips = clip_sources(reference, dataset.FRAMES)
    for direction in ("bwd", "fwd"):  # the forward clip's frame k wins
        name = clip_name(sequence, mask_id, direction)
        entries.update(
            clip_entries(
                out / "preds" / arm / f"{name}__1.zip",
                clips[direction],
                dataset.HEIGHT,
                dataset.WIDTH,
            )
        )
    base = times["time_base"]
    stamps = [
        FrameTime(index, pts, base, t_us, "pts")
        for index, (pts, t_us) in enumerate(times["frames"])
    ]
    header = {
        "format": predictions.FORMAT,
        **dataset.expected_header(digest, record, target),
        "time_base": base,
        "target_source": "manual_prompt",
        "producer": producer(arm),
    }
    path = out / "predictions" / arm / f"{sequence}_{mask_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.write(path, header, journal.records(stamps, entries))
    return path, dataset.FRAMES - len(entries)


def scorer():
    """scripts/evaluate.py, loaded by path (retro has an evaluate module too)."""
    spec = importlib.util.spec_from_file_location(
        "score_cli", ROOT / "scripts" / "evaluate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compact(segment, counts):
    primary = segment["thresholds"]["0.5"]
    return {
        "f1": primary["f1"],
        "precision": primary["precision"],
        "recall": primary["recall"],
        "mean_iou": segment["mean_iou"],
        "wrong_subject": counts["thresholds"]["0.5"]["wrong_subject"],
    }


def merge_and_score(
    arms=None, manifest_path=dataset.MANIFEST, data=dataset.DATA, work=WORK, out=OUT
):
    work, out = Path(work), Path(out)
    arms = arms or [a for a in ARMS if any((out / "preds" / a).glob("*.zip"))]
    if not arms:
        raise SystemExit(f"no masks under {out / 'preds'}")
    digest, records = development(manifest_path)
    score_files = scorer().score_files
    summary = {
        "split": SPLIT,
        "manifest_sha256": digest,
        "precision": PRECISION,
        "prompt": "ground-truth mask at the reference frame",
        "threshold": "IoU 0.5; arm values are micro averages over the targets",
        "arms": {},
    }
    for arm in arms:
        files, missing = [], {}
        for record in records:
            for target in record["targets"]:
                path, count = merge(arm, record, target, digest, work, out)
                files.append(path)
                missing[f"{record['sequence']}_{target['mask_track_id']}"] = count
        report = score_files(files, SPLIT, data, manifest_path)
        (out / f"report_{arm}.json").write_text(json.dumps(report, indent=1))
        whole = report["aggregate"]["segments"]["all"]
        targets = {}
        for unit in report["units"]:
            key = f"{unit['sequence']}_{unit['mask_track_id']}"
            segment = unit["segments"]["all"]
            targets[key] = {
                **compact(segment["metrics"], segment["counts"]),
                "not_processed": missing[key],
            }
        summary["arms"][arm] = {
            **compact(whole["micro"], whole["counts"]),
            "not_processed": sum(missing.values()),
            "targets": targets,
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def table(summary):
    def show(value):
        return "  -  " if value is None else f"{value:.3f}"

    lines = [
        f"{'arm':<12}{'F1':>7}{'prec':>7}{'recall':>7}{'mIoU':>7}{'wrong':>7}"
        f"{'unrun':>7}"
    ]
    for arm, row in summary["arms"].items():
        values = "".join(
            f"{show(row[k]):>7}" for k in ("f1", "precision", "recall", "mean_iou")
        )
        lines.append(
            f"{arm:<12}{values}{row['wrong_subject']:>7}{row['not_processed']:>7}"
        )
    keys = list(next(iter(summary["arms"].values()))["targets"])
    lines += ["", "F1 per target", f"{'arm':<12}" + "".join(f"{k:>10}" for k in keys)]
    for arm, row in summary["arms"].items():
        values = "".join(f"{show(row['targets'][k]['f1']):>10}" for k in keys)
        lines.append(f"{arm:<12}{values}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    running = commands.add_parser("run")
    running.add_argument("arms", nargs="+", choices=sorted(ARMS))
    running.add_argument("--python", required=True)
    running.add_argument("--hours", type=float, default=12, help="limit per arm")
    scoring = commands.add_parser("merge-and-score")
    scoring.add_argument("arms", nargs="*", help="default: every arm with masks")
    args = parser.parse_args()
    if args.command == "prepare":
        started = time.time()
        listing = prepare_clips()
        size = sum(p.stat().st_size for p in (WORK / "decoded").rglob("*") if p.is_file())
        print(
            f"{len(listing)} clips, {sum(v['frames'] for v in listing)} clip frames, "
            f"{size / 1e9:.2f} GB, {time.time() - started:.0f} s"
        )
    elif args.command == "run":
        failed = run_arms(args.python, args.arms, args.hours)
        if failed:
            raise SystemExit(f"incomplete: {' '.join(failed)}")
    else:
        unknown = [a for a in args.arms if a not in ARMS]
        if unknown:
            parser.error(f"unknown arms: {unknown}")
        print(table(merge_and_score(args.arms)))


if __name__ == "__main__":
    main()
