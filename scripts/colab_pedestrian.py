"""Run one arm of the pedestrian comparison on a prepared Colab runtime.

Run with:  colab exec -s NAME --timeout 20000 -f scripts/colab_pedestrian.py
Run scripts/colab_setup.py first. SAM 2.1 Large, bfloat16.
"""

import subprocess
import sys
from pathlib import Path

REPO = Path("/content/retro-video-lab")
subprocess.run(["git", "-C", str(REPO), "pull", "-q"], check=True)
# SAM 2 is installed in this runtime, so its "source folder" is empty.
(REPO / "data" / "local" / "repos" / "sam2" / "installed").mkdir(
    parents=True, exist_ok=True
)
script = str(REPO / "scripts" / "pedestrian.py")
for command in (["prepare"], ["run", "--python", sys.executable, "sam2_large"]):
    process = subprocess.Popen(
        [sys.executable, script, *command],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in process.stdout:
        print(line, end="", flush=True)
    print(command[0], "exit", process.wait(), flush=True)
