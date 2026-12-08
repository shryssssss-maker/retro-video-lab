"""Write a private notebook folder for one session of run.py.

Usage: python kaggle/general/make_notebook.py CONFIG.json SLUG COMMIT OUT_DIR
"""

import json
import sys
from pathlib import Path

IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
)
OWNER = "shreyassingh26"

CELL = """import io, json, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

STARTED = time.time()
COMMIT = {commit!r}
CONFIG = {config}
URL = f"https://github.com/shryssssss-maker/retro-video-lab/archive/{{COMMIT}}.tar.gz"

data = urllib.request.urlopen(URL, timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
    archive.extractall("/tmp/repo", filter="data")
Path("/tmp/config.json").write_text(json.dumps(CONFIG))
script = f"/tmp/repo/retro-video-lab-{{COMMIT}}/kaggle/general/run.py"
command = [sys.executable, script, "/tmp/config.json", "--started", str(STARTED),
           "--code-commit", COMMIT]
process = subprocess.Popen(command, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="")
print("exit code", process.wait())
"""


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    slug, commit, out = sys.argv[2], sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    source = CELL.format(commit=commit, config=repr(config))
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    metadata = {
        "id": f"{OWNER}/{slug}",
        "title": slug.replace("-", " "),
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        # The DAVIS copy is a third-party mirror; prepare.py accepts a file only
        # if it matches the official archive's size and checksum.
        "dataset_sources": [
            "lingyihong/longterm-vos",
            "namisanajahraisa/davis-2017-trainval-480p",
        ],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "docker_image": IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    (out / f"{slug}.ipynb").write_text(json.dumps(notebook, indent=1), newline="\n")
    (out / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", newline="\n"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
