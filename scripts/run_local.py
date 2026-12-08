"""Run arms of the general-object benchmark on this machine's GPU.

Usage: python scripts/run_local.py --python GPU_PYTHON --out NAME
           [--only VIDEO ...] [--hours H] ARM...
DAVIS development videos only (the long videos are on Kaggle). Run after
scripts/fetch_local.py. Output goes to artifacts/general/NAME/, laid out like
a Kaggle session's, so scripts/analyze_general.py reads both.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "data" / "local"
sys.path[:0] = [str(ROOT / "kaggle" / "general")]

from prepare import prepare  # noqa: E402
from run import ARMS, CHECKPOINTS  # noqa: E402


def source(name):
    return next((LOCAL / "repos" / name).iterdir())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arms", nargs="+", choices=sorted(ARMS))
    parser.add_argument("--python", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--hours", type=float, default=3)
    args = parser.parse_args()
    out = ROOT / "artifacts" / "general" / args.out
    out.mkdir(parents=True, exist_ok=True)
    data = LOCAL / ("data_" + ("smoke" if args.only else "davis"))
    if not (data / "videos.json").exists():
        os.environ["DAVIS_ROOT"] = str(LOCAL / "DAVIS")
        prepare(data, sets=("davis",), only=args.only)
    utils = source("sam2") / "sav_dataset" / "utils"
    deadline = time.time() + args.hours * 3600
    summary = {"arms": {}, "machine": "local", "only": args.only}
    for arm in args.arms:
        module, variant = ARMS[arm]
        adapter = __import__(f"adapters.{module}", fromlist=["x"])
        repo = source(module) if adapter.REPO else None
        job = {
            "arm": arm,
            "module": module,
            "variant": variant,
            "repo": str(repo) if repo else None,
            "checkpoint": str(LOCAL / CHECKPOINTS[variant][0]),
            "data": str(data),
            "out": str(out),
            "deadline": deadline,
        }
        path = out / f"job_{arm}.json"
        path.write_text(json.dumps(job))
        packages = repo / adapter.PYTHONPATH if repo else source("sam2")
        extras = os.pathsep.join([str(packages), str(LOCAL / "extras")])
        env = {**os.environ, "PYTHONPATH": extras, "TQDM_DISABLE": "1"}
        started = time.time()
        with open(out / f"log_{arm}.txt", "w", encoding="utf-8") as log:
            code = subprocess.run(
                [
                    args.python,
                    str(ROOT / "kaggle" / "general" / "worker.py"),
                    str(path),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=out,
            ).returncode
        stats = out / "stats" / f"{arm}.json"
        rows = json.loads(stats.read_text())["objects"] if stats.exists() else []
        errors = [r["error"] for r in rows if r["error"]]
        result = {
            "exit": code,
            "seconds": round(time.time() - started, 1),
            "complete_objects": sum(r["complete"] for r in rows),
            "failed_objects": len(errors),
            "first_error": errors[0].strip().splitlines()[-1] if errors else None,
        }
        summary["arms"][arm] = result
        print(arm, json.dumps(result), flush=True)
        subprocess.run(
            [
                args.python,
                str(ROOT / "kaggle" / "general" / "score.py"),
                str(data),
                str(out),
                str(utils),
            ],
            stdout=subprocess.DEVNULL,
            check=False,
            env=env,
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
