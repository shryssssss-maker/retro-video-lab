"""Re-check tracked masks against the reference face, and score before and after.

Usage: python scripts/verify_tracks.py     (CPU; needs the face index)
Reads artifacts/search/tracks, applies retro.search.verify, writes
<query>.checked.jsonl and checked.json. Frames that fail become "uncertain".
The rule was written after seeing the first two tracked queries, so it is not
an untouched test of it.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retro import dataset, masks, predictions, search  # noqa: E402
from retro.evaluate import aggregate, score_unit  # noqa: E402

OUT = ROOT / "artifacts" / "search"
H, W = dataset.HEIGHT, dataset.WIDTH


def evidence_for(frames, faces, reference, height=H):
    """{frame: best similarity of a face lying inside the mask}."""
    found = {}
    for face in faces:
        runs = frames[face.frame].runs
        if not runs:
            continue
        x, y, w, h = face.box
        area = [(c * height + y, c * height + y + h) for c in range(x, x + w)]
        if masks.intersection(area, runs) >= 0.5 * w * h:
            value = search.similarity(reference, face.embedding)
            found[face.frame] = max(value, found.get(face.frame, -1.0))
    return found


def reference_embeddings():
    """The portraits' embeddings, written by `photo_search.py evaluate`."""
    return json.loads((OUT / "references.json").read_text())


def main():
    report = json.loads((OUT / "recognition.json").read_text())
    accept = report["accept_threshold"]
    manifest, _ = dataset.load_manifest()
    records = {r["sequence"]: r for r in manifest["splits"]["development"]}
    truth, faces = {}, {}
    references = reference_embeddings()
    rows, before_units, after_units = [], [], []
    for query in report["queries"]:
        name = f"q_{query['character']}_in_{query['searched_video']}"
        path = OUT / "tracks" / f"{name}.jsonl"
        if query["outcome"] != "matched" or not path.exists():
            continue
        sequence = query["searched_video"]
        if sequence not in truth:
            truth[sequence] = dataset.load_ground_truth(records[sequence])
            faces[sequence] = [
                search.Face(
                    r["frame"], tuple(r["box"]), r["score"], tuple(r["embedding"])
                )
                for r in json.loads((OUT / f"faces_{sequence}.json").read_text())
            ]
        header, items = predictions.read(path)
        frames = predictions.validate(
            header, items, expected={}, frame_count=len(items), height=H, width=W
        )
        seen = evidence_for(frames, faces[sequence], references[query["character"]])
        visible = [i for i, f in enumerate(frames) if f.runs]
        kept = search.verify(visible, seen, accept, query["match_frame"])
        checked = [
            item
            if item["status"] != "visible_prediction" or i in kept
            else {
                "frame": item["frame"],
                "pts": item["pts"],
                "t_us": item["t_us"],
                "status": "uncertain",
            }
            for i, item in enumerate(items)
        ]
        predictions.write(OUT / "tracks" / f"{name}.checked.jsonl", header, checked)
        wanted = (
            int(query["character"].split("_")[1]) if query["character_present"] else -1
        )
        row = {"query": name, "frames_with_mask": len(visible), "kept": len(kept)}
        for label, source, units in (
            ("before", items, before_units),
            ("after", checked, after_units),
        ):
            scored = predictions.validate(
                header, source, expected={}, frame_count=len(source), height=H, width=W
            )
            unit = score_unit(truth[sequence], wanted, query["match_frame"], scored)
            units.append(unit)
            row[label] = unit["segments"]["all"]["metrics"]["thresholds"]["0.5"]
        rows.append(row)
        print(
            f"{name}: F1 {row['before']['f1']} -> {row['after']['f1']}, "
            f"precision {row['before']['precision']} -> {row['after']['precision']}"
        )

    def micro(units):
        if not units:
            return None
        return aggregate(units)["segments"]["all"]["micro"]["thresholds"]["0.5"]

    result = {"queries": rows, "before": micro(before_units), "after": micro(after_units)}
    (OUT / "checked.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"before": result["before"], "after": result["after"]}, indent=1))


if __name__ == "__main__":
    main()
