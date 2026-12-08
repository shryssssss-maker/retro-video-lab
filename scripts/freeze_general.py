"""Write the frozen general-object (non-human) benchmark manifest.

Usage: python scripts/freeze_general.py META_DIR
META_DIR holds DAVIS davis_semantics.json and val.txt, and LVOS valid_meta.json.
The rules were fixed before any model output existed on these videos.
"""

import hashlib
import json
import sys
from pathlib import Path

SEED = 20261209
OUT = Path(__file__).resolve().parent.parent / "manifests" / "general-vos-v1.json"
SCREEN, HELD_OUT = 12, 12
# Judged from the first frame and its mask alone, in the seeded order.
EXCLUDED = {
    "x3nD3QQ9": "the annotated motorcycle includes its rider",
    "d83wYdy0": "no annotated object in the first frame",
    "cUD1dwuP": "every annotated object is a person",
}
OBJECT = {}  # LVOS videos use object 1, the lowest non-human id, in every kept case


def main():
    meta = Path(sys.argv[1])
    categories = json.loads((meta / "davis_semantics.json").read_text())
    davis = []
    for video in (meta / "val.txt").read_text().split():
        keep = {int(i): c for i, c in categories[video].items() if c != "person"}
        if keep:
            davis.append({"video": video, "objects": dict(sorted(keep.items()))})
    lvos_meta = json.loads((meta / "valid_meta.json").read_text())["videos"]
    order = sorted(
        lvos_meta,
        key=lambda v: hashlib.sha256(f"{SEED}:{v}".encode()).hexdigest(),
    )
    eligible = []
    for video in order:
        if video not in EXCLUDED:
            obj = OBJECT.get(video, 1)
            info = lvos_meta[video]["objects"][str(obj)]["frame_range"]
            eligible.append(
                {"video": video, "object": obj, "frames": int(info["frame_nums"])}
            )
    manifest = {
        "name": "general-vos-v1",
        "seed": SEED,
        "scope": "Non-human objects. First-frame mask prompt, forward tracking only.",
        "rules": {
            "davis2017_val": "every object whose DAVIS category is not person",
            "lvos_v1_val": (
                "videos ordered by SHA-256 of '<seed>:<video>'; excluded ones "
                f"skipped; first {SCREEN} are development, next {HELD_OUT} held out"
            ),
            "excluded_lvos": EXCLUDED,
        },
        "sources": {
            "davis": "DAVIS-2017-trainval-480p.zip (data.vision.ee.ethz.ch)",
            "lvos": "Kaggle dataset lingyihong/longterm-vos, valid split",
        },
        "development": {"davis": davis, "lvos": eligible[:SCREEN]},
        "held_out": {"lvos": eligible[SCREEN : SCREEN + HELD_OUT]},
    }
    OUT.write_text(json.dumps(manifest, indent=1) + "\n", newline="\n")
    objects = sum(len(v["objects"]) for v in davis)
    print(f"davis videos {len(davis)} objects {objects}")
    for part in ("development", "held_out"):
        videos = manifest[part]["lvos"]
        print(part, "lvos", len(videos), "frames", sum(v["frames"] for v in videos))
    print(hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
