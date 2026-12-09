"""Upload a portrait and a video, get the person's appearances back.

Run:  .venv/Scripts/python -m uvicorn app.server:app --port 8000
The search itself runs in a separate process (scripts/photo_search.py query) with
the Python that has the GPU libraries, named in data/local/gpu_python.txt.
Prototype for computer-generated characters only.
"""

import csv
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

ROOT = Path(__file__).resolve().parent.parent
JOBS = ROOT / "artifacts" / "app" / "jobs"
EXPORTS = ROOT / "artifacts" / "search" / "export"
SAMPLES = ROOT / "data" / "motsynth"
app = FastAPI(title="Photo search prototype")
running = {}


def gpu_python():
    file = ROOT / "data" / "local" / "gpu_python.txt"
    return file.read_text().strip() if file.exists() else sys.executable


def child_env():
    paths = [str(ROOT / "data" / "local" / "extras")]
    repos = ROOT / "data" / "local" / "repos" / "sam2"
    paths += [str(p) for p in sorted(repos.glob("sam2-*"))] if repos.exists() else []
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(paths + [env.get("PYTHONPATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def samples():
    return sorted(p for p in SAMPLES.glob("*/video/*.mp4"))


@app.get("/", response_class=HTMLResponse)
def page():
    return (Path(__file__).with_name("index.html")).read_text(encoding="utf-8")


@app.get("/api/samples")
def list_samples():
    return [p.stem for p in samples()]


@app.post("/api/search")
async def start(
    portrait: UploadFile = File(...),
    video: UploadFile | None = File(None),
    sample: str = Form(""),
    mode: str = Form("follow"),
):
    job = uuid.uuid4().hex[:10]
    folder = JOBS / job
    folder.mkdir(parents=True)
    image = folder / "portrait.png"
    image.write_bytes(await portrait.read())
    if video is not None and video.filename:
        source = folder / ("video" + Path(video.filename).suffix.lower())
        with source.open("wb") as handle:
            while chunk := await video.read(1 << 20):
                handle.write(chunk)
    else:
        chosen = [p for p in samples() if p.stem == sample]
        if not chosen:
            raise HTTPException(400, "choose a video or upload one")
        source = chosen[0]
    log = (folder / "log.txt").open("w", encoding="utf-8")
    running[job] = subprocess.Popen(
        [
            gpu_python(),
            str(ROOT / "scripts" / "photo_search.py"),
            "query",
            "--portrait", str(image),
            "--video", str(source),
            "--name", job,
            "--result", str(folder / "result.json"),
            "--mode", mode if mode in ("follow", "clothes", "faces") else "follow",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=child_env(),
        cwd=str(ROOT),
    )
    return {"id": job}


def stage(folder):
    log = folder / "log.txt"
    if not log.exists():
        return ""
    lines = [
        l for l in log.read_text(encoding="utf-8", errors="replace").splitlines()
        if l.startswith("stage:")
    ]
    return lines[-1][7:] if lines else "starting"


def seconds(value):
    return f"{int(float(value)) // 60}:{float(value) % 60:04.1f}"


@app.get("/api/jobs/{job}")
def status(job: str):
    folder = JOBS / job
    if not folder.is_dir() or "/" in job or "\\" in job:
        raise HTTPException(404)
    result = folder / "result.json"
    if result.exists():
        data = json.loads(result.read_text())
        out = {"state": "done", "result": data, "appearances": [], "clips": []}
        sheet = EXPORTS / job / "appearances.csv"
        if data["outcome"] == "matched" and sheet.exists():
            with sheet.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    out["appearances"].append(
                        {
                            "from": seconds(row["start_s"]),
                            "to": seconds(row["last_s"]),
                            "clip": row["clip"],
                        }
                    )
            out["video"] = f"/files/{job}/annotated.mp4"
            out["csv"] = f"/files/{job}/appearances.csv"
        return out
    process = running.get(job)
    if process is not None and process.poll() is None:
        return {"state": "running", "stage": stage(folder)}
    tail = (folder / "log.txt").read_text(encoding="utf-8", errors="replace")[-600:]
    return {"state": "failed", "error": tail}


@app.get("/files/{job}/{name}")
def files(job: str, name: str):
    path = (EXPORTS / job / name).resolve()
    if EXPORTS.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)
