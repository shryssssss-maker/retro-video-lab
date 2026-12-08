"""Leaderboard, paired intervals and equivalence from downloaded session outputs.

Usage: python scripts/analyze_general.py RUN_DIR... [--out REPORT.json]
Each RUN_DIR is a session's `general` output folder (scores, stats, preds).

Comparisons use objects that both arms completed. Intervals resample videos:
the objects of one video are averaged first, because they are not independent.
"""

import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

BASE = "sam2_bplus"
SETS = ("davis", "lvos", "combined")
RESAMPLES, SEED = 20000, 20261209


def load(runs):
    """{arm: {(set, video, object): score row}} plus per-object run statistics."""
    scores, stats, preds = {}, {}, {}
    for run in map(Path, runs):
        rows = {}
        for path in run.glob("stats/*.json"):
            record = json.loads(path.read_text())
            for item in record["objects"]:
                rows[record["arm"], item["video"], item["object"]] = item
        for path in run.glob("scores/*/*.json"):
            row = json.loads(path.read_text())
            arm = row["arm"]
            info = rows.get((arm, row["video"], row["object"]))
            row["complete"] = info["complete"] if info else arm == "official"
            key = row["set"], row["video"], row["object"]
            scores.setdefault(arm, {})[key] = row
            stats.setdefault(arm, {})[key] = info
        for path in run.glob("preds/*/*.zip"):
            preds[path.parent.name, path.stem] = path
    return scores, stats, preds


def summarise(rows, stats):
    rows = list(rows)
    if not rows:
        return None
    total = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "wrong_object")}
    tp, fp, fn = total["tp"], total["fp"], total["fn"]

    def f1(r):
        bottom = 2 * r["tp"] + r["fp"] + r["fn"]
        return 2 * r["tp"] / bottom if bottom else None

    measured = [s for s in stats if s and s.get("frames_done")]
    frames = sum(s["frames_done"] for s in measured)
    seconds = sum(s["seconds"] for s in measured)
    macro = [v for v in map(f1, rows) if v is not None]
    ious = [r["mean_iou_visible"] for r in rows if r["mean_iou_visible"] is not None]
    return {
        "objects": len(rows),
        "j": round(float(np.mean([r["j"] for r in rows])), 2),
        "f": round(float(np.mean([r["f"] for r in rows])), 2),
        "j_and_f": round(float(np.mean([r["j_and_f"] for r in rows])), 2),
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "f1_micro": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
        "f1_macro": round(float(np.mean(macro)), 4) if macro else None,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "wrong_object_frames": total["wrong_object"],
        "absent_frames_with_mask": sum(r["absent_frames_with_mask"] for r in rows),
        "frames_per_second": round(frames / seconds, 2) if seconds else None,
        "peak_gpu_reserved_bytes": max(
            (s.get("gpu_reserved_bytes", 0) for s in measured), default=None
        ),
    }


def paired(arm, base, subset):
    """Mean J&F gain per video over shared complete objects, with a bootstrap."""
    gains = {}
    for key in sorted(set(arm) & set(base)):
        if subset != "combined" and key[0] != subset:
            continue
        if arm[key]["complete"] and base[key]["complete"]:
            gains.setdefault(key[1], []).append(
                arm[key]["j_and_f"] - base[key]["j_and_f"]
            )
    if not gains:
        return None
    values = np.array([np.mean(v) for _, v in sorted(gains.items())])
    rng = np.random.default_rng(SEED)
    draws = values[rng.integers(0, len(values), (RESAMPLES, len(values)))].mean(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "videos": len(values),
        "objects": sum(len(v) for v in gains.values()),
        "mean_gain": round(float(values.mean()), 2),
        "interval_95": [round(float(low), 2), round(float(high), 2)],
        "videos_better": int((values > 0.5).sum()),
        "videos_worse": int((values < -0.5).sum()),
    }


def masks(path):
    with zipfile.ZipFile(path) as archive:
        return {
            name: np.array(Image.open(BytesIO(archive.read(name)))) > 0
            for name in archive.namelist()
        }


def equivalence(scores, preds):
    """Our driver against Meta's script, object by object."""
    rows = []
    for key, theirs in sorted(scores.get("official", {}).items()):
        ours = scores.get(BASE, {}).get(key)
        name = f"{key[1]}__{key[2]}"
        if not ours or (BASE, name) not in preds:
            continue
        a, b = masks(preds["official", name]), masks(preds[BASE, name])
        ious = []
        for frame in sorted(set(a) & set(b)):
            union = (a[frame] | b[frame]).sum()
            ious.append((a[frame] & b[frame]).sum() / union if union else 1.0)
        rows.append(
            {
                "video": key[1],
                "object": key[2],
                "frames_compared": len(ious),
                "frames_missing": len(set(a) ^ set(b)),
                "mask_iou_mean": round(float(np.mean(ious)), 4),
                "mask_iou_min": round(float(np.min(ious)), 4),
                "j_and_f_official": round(theirs["j_and_f"], 2),
                "j_and_f_ours": round(ours["j_and_f"], 2),
                "difference": round(ours["j_and_f"] - theirs["j_and_f"], 2),
            }
        )
    return rows


def report(runs):
    scores, stats, preds = load(runs)
    out = {"arms": {}, "paired_vs_baseline": {}, "equivalence": []}
    for arm, rows in sorted(scores.items()):
        out["arms"][arm] = {}
        for subset in SETS:
            keys = [k for k in rows if subset in ("combined", k[0])]
            done = [k for k in keys if rows[k]["complete"]]
            entry = summarise((rows[k] for k in done), (stats[arm][k] for k in done))
            if entry:
                entry["incomplete_objects"] = len(keys) - len(done)
            out["arms"][arm][subset] = entry
        if arm not in (BASE, "official") and BASE in scores:
            out["paired_vs_baseline"][arm] = {
                s: paired(rows, scores[BASE], s) for s in SETS
            }
    out["equivalence"] = equivalence(scores, preds)
    return out


def main():
    args = sys.argv[1:]
    target = None
    if "--out" in args:
        index = args.index("--out")
        target = Path(args[index + 1])
        del args[index : index + 2]
    result = report(args)
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=1) + "\n")
    for subset in SETS:
        print(f"== {subset}")
        ranked = sorted(
            (a for a in result["arms"] if result["arms"][a][subset]),
            key=lambda a: -result["arms"][a][subset]["j_and_f"],
        )
        for arm in ranked:
            row = result["arms"][arm][subset]
            gain = (result["paired_vs_baseline"].get(arm) or {}).get(subset)
            extra = (
                f"gain {gain['mean_gain']:+.2f} {gain['interval_95']}" if gain else ""
            )
            print(
                f"{arm:12s} n={row['objects']:2d} (+{row['incomplete_objects']} "
                f"incomplete) J&F {row['j_and_f']:6.2f} F1 {row['f1_micro']:.3f} "
                f"fps {row['frames_per_second']} {extra}"
            )
    if result["equivalence"]:
        rows = result["equivalence"]
        worst = max(rows, key=lambda r: abs(r["difference"]))
        print(
            f"equivalence: {len(rows)} objects, mean mask IoU "
            f"{np.mean([r['mask_iou_mean'] for r in rows]):.4f}, largest J&F "
            f"difference {worst['difference']:+.2f} ({worst['video']} "
            f"{worst['object']})"
        )


if __name__ == "__main__":
    main()
