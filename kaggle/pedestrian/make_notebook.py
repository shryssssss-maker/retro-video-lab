"""Write the private notebook for the pedestrian comparison.

Usage: python kaggle/pedestrian/make_notebook.py ARM1,ARM2 HOURS COMMIT OUT_DIR
"""

import json
import sys
from pathlib import Path

CELL = """import io, subprocess, sys, tarfile, urllib.request
COMMIT = {commit!r}
URL = f"https://github.com/shryssssss-maker/retro-video-lab/archive/{{COMMIT}}.tar.gz"
data = urllib.request.urlopen(URL, timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
    archive.extractall("/tmp/repo", filter="data")
script = f"/tmp/repo/retro-video-lab-{{COMMIT}}/kaggle/pedestrian/kaggle_pedestrian.py"
process = subprocess.Popen([sys.executable, script, {arms!r}, {hours!r}],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="")
print("exit code", process.wait())
"""

arms, hours, commit, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
slug = sys.argv[5] if len(sys.argv) > 5 else "retro-people"
notebook = {
    "cells": [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": CELL.format(commit=commit, arms=arms, hours=hours).splitlines(
                keepends=True
            ),
        }
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
metadata = {
    "id": f"shreyassingh26/{slug}",
    "title": slug.replace("-", " "),
    "code_file": f"{slug}.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "dataset_sources": [],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
    "machine_shape": "NvidiaTeslaT4",
}
(out / f"{slug}.ipynb").write_text(json.dumps(notebook, indent=1), newline="\n")
(out / "kernel-metadata.json").write_text(
    json.dumps(metadata, indent=2) + "\n", newline="\n"
)
print(f"wrote {out}")
