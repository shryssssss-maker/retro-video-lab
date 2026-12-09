"""Score the clothing-colour check, alone and on top of the face re-check.

Usage: python scripts/tune_appearance.py calibration        # all thresholds
       python scripts/tune_appearance.py evaluation MODE TAU  # one frozen setting
MODE is `follow` (no face check) or `face` (face re-check, then colour).
Needs artifacts/search/appearance.json (scripts/appearance.py).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from retro import predictions, search  # noqa: E402
from retro.evaluate import aggregate, score_unit  # noqa: E402
from appearance import smooth  # noqa: E402
from tune_recheck import H, OUT, W, load  # noqa: E402

TAUS = [None, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
STRIDE = 5


def score(accept, rows, appearance, mode, tau):
    units = []
    for q, truth, header, items, frames, seen in rows:
        name = f"q_{q['character']}_in_{q['searched_video']}"
        visible = [i for i, f in enumerate(frames) if f.runs]
        if mode == "face":
            kept = search.verify(
                visible, seen, accept, q["match_frame"],
                stretch_gate=0.30, anchor_floor=-1.0,
            )
        else:
            kept = set(visible)
        if tau is not None:
            look = smooth(appearance[name]["sims"], len(items))
            kept = {f for f in kept if look.get(f, 1.0) >= tau}
        checked = [
            it
            if it["status"] != "visible_prediction" or i in kept
            else {"frame": it["frame"], "pts": it["pts"], "t_us": it["t_us"], "status": "uncertain"}
            for i, it in enumerate(items)
        ]
        scored = predictions.validate(
            header, checked, expected={}, frame_count=len(checked), height=H, width=W
        )
        wanted = int(q["character"].split("_")[1]) if q["character_present"] else -1
        units.append(score_unit(truth, wanted, q["match_frame"], scored))
    return aggregate(units)["segments"]["all"]["micro"]["thresholds"]["0.5"]


def main():
    split = sys.argv[1]
    accept, rows = load(split)
    appearance = json.loads((OUT / "appearance.json").read_text())
    settings = (
        [(sys.argv[2], float(sys.argv[3]))]
        if len(sys.argv) > 3
        else [(m, t) for m in ("follow", "face") for t in TAUS]
    )
    table = []
    for mode, tau in settings:
        m = score(accept, rows, appearance, mode, tau)
        table.append({"mode": mode, "tau": tau, **{k: round(m[k], 3) for k in ("precision", "recall", "f1", "wrong_subject_rate")}})
        print(table[-1], flush=True)
    name = f"appearance_{split}" + ("_frozen" if len(sys.argv) > 3 else "") + ".json"
    (OUT / name).write_text(json.dumps({"queries": len(rows), "table": table}, indent=1))


if __name__ == "__main__":
    main()
