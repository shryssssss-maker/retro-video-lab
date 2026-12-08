"""Demo clip and appearance times from the Phase 3 predictions (needs the .venv).

Usage: python scripts/make_demo.py PREDICTION_FOLDER
Writes artifacts/phase3/demo/demo.mp4 and appearances.csv (ignored by Git; the
pictures are MOTSynth material). The segments are hand-picked to show two good
cases and one failure; they are not a measure of accuracy.
"""

import csv
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import av  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from overlay import paint, to_array  # noqa: E402
from retro import dataset, masks, media, predictions  # noqa: E402

OUT = dataset.ROOT / "artifacts" / "phase3" / "demo"
H, W = dataset.HEIGHT, dataset.WIDTH
SIZE = (1280, 720)
SEGMENTS = (  # sequence, target, first frame, last frame, caption
    ("144", 2036, 60, 240, "Good case: followed backward and forward"),
    ("051", 2009, 1, 151, "Good case: small, distant person"),
    ("144", 2026, 680, 920, "Failure: moves to a different person"),
)


def appearances(records):
    """(first, last) frames of each unbroken stretch with a predicted mask."""
    found = []
    for item in records:
        if item["status"] != "visible_prediction":
            continue
        if found and item["frame"] == found[-1][1]["frame"] + 1:
            found[-1][1] = item
        else:
            found.append([item, item])
    return found


def draw(image, record, caption, k, sequence, font):
    inset = None
    if record["status"] == "visible_prediction":
        runs = masks.decode(record["rle"], H, W)
        image = paint(image, to_array(runs))
        x, y, width, height = masks.bounding_box(runs, H)
        if height < 200 and width < 200:  # too small to see: show it enlarged
            left = min(max(0, x + width // 2 - 80), W - 160)
            top = min(max(0, y + height // 2 - 80), H - 160)
            crop = Image.fromarray(image[top : top + 160, left : left + 160])
            inset = crop.resize((360, 360), Image.Resampling.LANCZOS)
    picture = Image.fromarray(image).resize(SIZE)
    if inset:
        picture.paste(inset, (SIZE[0] - 372, 78))
        box = (SIZE[0] - 372, 78, SIZE[0] - 12, 438)
        ImageDraw.Draw(picture).rectangle(box, outline="white", width=2)
    pen = ImageDraw.Draw(picture)
    index = record["frame"]
    side = "marked by hand here" if index == k else "before" if index < k else "after"
    pen.rectangle((0, 0, SIZE[0], 66), fill="black")
    pen.text((12, 6), caption, fill="white", font=font)
    pen.text(
        (12, 36),
        f"video {sequence}   {record['t_us'] / 1e6:6.2f} s   {side} (frame {k})",
        fill=(200, 200, 200),
        font=font,
    )
    return picture


def main():
    folder = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for path in sorted(folder.glob("*_*.jsonl")):
        if path.name.endswith(".journal.jsonl"):
            continue
        header, records = predictions.read(path)
        loaded[header["sequence"], header["mask_track_id"]] = header, records

    with open(OUT / "appearances.csv", "w", newline="", encoding="utf-8") as file:
        table = csv.writer(file)
        table.writerow(["video", "target", "start_s", "end_s", "relative_to_mark"])
        for (sequence, target), (header, records) in loaded.items():
            k = header["reference_frame"]
            for first, last in appearances(records):
                if last["frame"] < k:
                    side = "before"
                elif first["frame"] > k:
                    side = "after"
                else:
                    side = "contains"
                start, end = first["t_us"] / 1e6, last["t_us"] / 1e6
                table.writerow([sequence, target, start, end, side])

    font = ImageFont.load_default(size=24)
    with av.open(str(OUT / "demo.mp4"), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 20)
        count = 0
        for sequence, target, first, last, caption in SEGMENTS:
            header, records = loaded[sequence, target]
            video = dataset.DATA / sequence / "video" / f"{sequence}.mp4"
            for time, frame in media.frames(video):
                if time.frame_index > last:
                    break
                if time.frame_index < first:
                    continue
                picture = draw(
                    frame.to_ndarray(format="rgb24"),
                    records[time.frame_index],
                    caption,
                    header["reference_frame"],
                    sequence,
                    font,
                )
                out = av.VideoFrame.from_image(picture)
                out.pts = count
                count += 1
                container.mux(stream.encode(out))
        container.mux(stream.encode())
    print(f"demo.mp4: {count} frames, {count / 20:.1f} s")


if __name__ == "__main__":
    main()
