"""Choose the re-check's stretch gate on the calibration matches, then score it.

Usage: python scripts/tune_recheck.py calibration         # try gates, write a table
       python scripts/tune_recheck.py evaluation GATE     # score one frozen gate
Needs tracks under artifacts/search/tracks for the split (photo_search.py track
--split ...). Gate None is the earlier rule. Nothing here reads held-back
results when choosing the gate.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retro import dataset, predictions, search  # noqa: E402
from retro.evaluate import aggregate, score_unit  # noqa: E402
from verify_tracks import evidence_for, reference_embeddings  # noqa: E402

OUT = ROOT / "artifacts" / "search"
H, W = dataset.HEIGHT, dataset.WIDTH
GATES = [None, 0.30, 0.35, 0.40, 0.45, 0.50]
FLOORS = [None, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def load(split):
    report = json.loads((OUT / "recognition.json").read_text())
    manifest, _ = dataset.load_manifest()
    records = {r["sequence"]: r for r in manifest["splits"]["development"]}
    references = reference_embeddings()
    truth, faces, rows = {}, {}, []
    for q in report["queries"]:
        name = f"q_{q['character']}_in_{q['searched_video']}"
        path = OUT / "tracks" / f"{name}.jsonl"
        if q["split"] != split or q["outcome"] != "matched" or not path.exists():
            continue
        seq = q["searched_video"]
        if seq not in truth:
            truth[seq] = dataset.load_ground_truth(records[seq])
            faces[seq] = [
                search.Face(r["frame"], tuple(r["box"]), r["score"], tuple(r["embedding"]))
                for r in json.loads((OUT / f"faces_{seq}.json").read_text())
            ]
        header, items = predictions.read(path)
        frames = predictions.validate(
            header, items, expected={}, frame_count=len(items), height=H, width=W
        )
        seen = evidence_for(frames, faces[seq], references[q["character"]])
        rows.append((q, truth[seq], header, items, frames, seen))
    return report["accept_threshold"], rows


def score(accept, rows, gate, floor=None):
    units = []
    for q, truth, header, items, frames, seen in rows:
        visible = [i for i, f in enumerate(frames) if f.runs]
        kept = search.verify(
            visible, seen, accept, q["match_frame"], stretch_gate=gate, anchor_floor=floor
        )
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


def main_floor(split, gate):
    """Try the anchor floor with the stretch gate fixed at `gate`."""
    accept, rows = load(split)
    table = []
    for floor in ([float(sys.argv[4])] if len(sys.argv) > 4 else FLOORS):
        m = score(accept, rows, gate, floor)
        table.append({"floor": floor, **{k: round(m[k], 3) for k in ("precision", "recall", "f1", "wrong_subject_rate")}})
        print(table[-1], flush=True)
    (OUT / f"recheck_floor_{split}.json").write_text(json.dumps({"queries": len(rows), "gate": gate, "table": table}, indent=1))


def main():
    if len(sys.argv) > 3 and sys.argv[2] == "floor":
        return main_floor(sys.argv[1], float(sys.argv[3]))
    split = sys.argv[1]
    accept, rows = load(split)
    gates = [float(sys.argv[2])] if len(sys.argv) > 2 else GATES
    table = []
    for gate in gates:
        m = score(accept, rows, gate)
        table.append({"gate": gate, **{k: round(m[k], 3) for k in ("precision", "recall", "f1", "wrong_subject_rate")}})
        print(table[-1], flush=True)
    name = f"recheck_{split}.json"
    (OUT / name).write_text(json.dumps({"queries": len(rows), "table": table}, indent=1))
    print(f"{len(rows)} queries; wrote {name}")


if __name__ == "__main__":
    main()
