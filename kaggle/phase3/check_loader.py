"""Compare FrameStore with SAM 2's own JPEG loader on synthetic fixtures.

Usage: python check_loader.py OUT.json
Exits 1 unless every value is identical. Runs on the CPU.
"""

import json
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import av  # noqa: E402
from PIL import Image  # noqa: E402
from sam2_frames import FrameStore  # noqa: E402

SIZE = 1024
HEIGHT, WIDTH = 1080, 1920


def pictures():
    """Noise, gradients, fine checks, black and white."""
    rng = np.random.default_rng(20261209)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    checks = ((x // 3 + y // 3) % 2 * 255).astype(np.uint8)
    return [
        rng.integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8),
        np.stack([x % 256, y % 256, (x + y) % 256], axis=-1).astype(np.uint8),
        np.repeat(checks[..., None], 3, axis=2),
        np.zeros((HEIGHT, WIDTH, 3), np.uint8),
        np.full((HEIGHT, WIDTH, 3), 255, np.uint8),
    ]


def write_video(path, images):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 20)
        for index, image in enumerate(images):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = index
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def compare(name, store, official):
    images, height, width = official
    if (height, width) != (store.height, store.width) or len(images) != len(store):
        return {"fixture": name, "equal": False, "reason": "size or count differs"}
    worst, equal = 0.0, True
    for index in range(len(store)):
        theirs = images[index].numpy()
        ours = store[index].numpy()
        equal &= theirs.dtype == ours.dtype and np.array_equal(theirs, ours)
        worst = max(worst, float(np.abs(theirs - ours).max()))
    return {
        "fixture": name,
        "frames": len(store),
        "equal": bool(equal),
        "largest_difference": worst,
    }


def run(official_loader):
    """official_loader(folder) -> (frames, height, width)."""
    results = []
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)

        # 1. Real JPEG files, read by both loaders.
        folder = work / "jpeg"
        folder.mkdir()
        store = FrameStore(5, SIZE)
        for index, picture in enumerate(pictures()):
            path = folder / f"{index:05d}.jpg"
            Image.fromarray(picture).save(path, quality=95)
            store.add(np.array(Image.open(path).convert("RGB")))
        results.append(compare("jpeg files", store, official_loader(str(folder))))

        # 2. Our video path. The same decoded pixels are saved losslessly as PNG
        # data under .jpg names, which is all the official loader accepts.
        video = work / "fixture.mp4"
        write_video(video, pictures())
        store = FrameStore.from_video(video, SIZE, 5)
        folder = work / "decoded"
        folder.mkdir()
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                image = Image.fromarray(frame.to_ndarray(format="rgb24"))
                image.save(folder / f"{index:05d}.jpg", format="PNG")
        results.append(compare("decoded video", store, official_loader(str(folder))))
    return {"equal": all(r["equal"] for r in results), "fixtures": results}


def main():
    import torch
    from sam2.utils.misc import load_video_frames_from_jpg_images

    def official(folder):
        return load_video_frames_from_jpg_images(
            video_path=folder,
            image_size=SIZE,
            offload_video_to_cpu=True,
            compute_device=torch.device("cpu"),
        )

    report = run(official)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    raise SystemExit(0 if report["equal"] else 1)


if __name__ == "__main__":
    main()
