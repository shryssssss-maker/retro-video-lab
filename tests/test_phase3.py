"""Phase 3 code without a GPU.

PyTorch and SAM 2 are replaced by small stand-ins that copy the parts of their
interface this code calls (SAM 2 at the pinned commit). These tests say nothing
about the model.
"""

import contextlib
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as coco

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kaggle" / "phase3"))
sys.path.insert(0, str(ROOT / "scripts"))

import check_loader  # noqa: E402
import run_phase3  # noqa: E402
import track  # noqa: E402
from sam2_frames import IMG_MEAN, IMG_STD, FrameStore  # noqa: E402

from retro import dataset, journal, masks, predictions  # noqa: E402


class Tensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def numpy(self):
        return self.array

    def cpu(self):
        return self

    def all(self):
        return Tensor(self.array.all())

    def __bool__(self):
        return bool(self.array)

    def __getitem__(self, key):
        return Tensor(self.array[key])

    def __gt__(self, other):
        return Tensor(self.array > other)

    def __len__(self):
        return len(self.array)


def order(start, count, limit, reverse):
    """The frames propagate_in_video visits."""
    limit = count if limit is None else limit
    if reverse:
        return range(start, max(start - limit, 0) - 1, -1) if start > 0 else range(0)
    return range(start, min(start + limit, count - 1) + 1)


@pytest.fixture
def fake_model(monkeypatch):
    """Stand-ins for torch and sam2. The mask is the prompt box on even frames."""
    torch = types.ModuleType("torch")
    torch.from_numpy = Tensor
    torch.isfinite = lambda t: Tensor(np.isfinite(t.array))
    torch.inference_mode = contextlib.nullcontext
    torch.autocast = lambda device, dtype: contextlib.nullcontext()
    torch.float16 = "float16"
    torch.cuda = types.SimpleNamespace(
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 1,
        max_memory_reserved=lambda: 2,
    )
    sam2 = types.ModuleType("sam2")
    video = types.ModuleType("sam2.sam2_video_predictor")
    video.load_video_frames = None
    build = types.ModuleType("sam2.build_sam")
    calls = []

    class Predictor:
        image_size = 32

        def init_state(self, video_path, offload_video_to_cpu=False):
            images, height, width = video.load_video_frames(
                video_path=video_path,
                image_size=self.image_size,
                offload_video_to_cpu=offload_video_to_cpu,
                async_loading_frames=False,
                compute_device="cpu",
            )
            return {"images": images, "size": (height, width)}

        def add_new_points_or_box(self, state, frame_idx, obj_id, box):
            state["box"] = box.astype(int)
            calls.append(("prompt", frame_idx, box.tolist()))

        def propagate_in_video(
            self, state, start_frame_idx, max_frame_num_to_track, reverse
        ):
            count = len(state["images"])
            for index in order(
                start_frame_idx, count, max_frame_num_to_track, reverse
            ):
                assert state["images"][index].numpy().shape == (3, 32, 32)
                logits = np.full((1, 1, *state["size"]), -1.0, np.float32)
                x0, y0, x1, y1 = state["box"]
                if index % 2 == 0:
                    logits[0, 0, y0:y1, x0:x1] = 1.0
                yield index, [1], Tensor(logits)

    build.build_sam2_video_predictor = lambda config, ckpt, device: Predictor()
    sam2.sam2_video_predictor, sam2.build_sam = video, build
    for name, module in (
        ("torch", torch),
        ("sam2", sam2),
        ("sam2.sam2_video_predictor", video),
        ("sam2.build_sam", build),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def make_job(tmp_path, make_video, **changes):
    video = make_video("clip.mp4", [i * 50 for i in range(8)])
    identity = dataset.video_identity(video)
    record = {
        "sequence": "t1",
        "video": {"bytes": identity["bytes"], "zip_crc32": identity["crc32"]},
        "targets": [
            {
                "mask_track_id": mask_id,
                "reference_frame": 3,
                "prompt_box_xywh": [10, 12, 20, 15],
            }
            for mask_id in (2001, 2002)
        ],
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"splits": {"development": [record]}}))
    job = {
        "name": "t1",
        "sequence": "t1",
        "video": str(video),
        "frames": 8,
        "targets": [2001, 2002],
        "precisions": ["float16"],
        "probe": False,
        "manifest": str(manifest),
        "config": "config",
        "checkpoint": "checkpoint",
        "image_size": 32,
        "out": str(tmp_path / "out"),
        "deadline": time.time() + 600,
        "producer": {"name": "stand-in", "revision": "0"},
        **changes,
    }
    return job, record


def statuses(path):
    return [record["status"] for record in predictions.read(path)[1]]


def official_algorithm(array):
    """sam2/utils/misc.py: _load_img_as_tensor, then normalisation."""
    values = (array / 255.0).transpose(2, 0, 1).astype(np.float32)
    values -= np.array(IMG_MEAN, np.float32)[:, None, None]
    values /= np.array(IMG_STD, np.float32)[:, None, None]
    return values


def test_store_gives_the_official_values_for_every_input():
    store = FrameStore(1, 64)
    rgb = np.random.default_rng(1).integers(0, 256, (64, 64, 3), np.uint8)
    rgb[:4, :64] = np.arange(256, dtype=np.uint8).reshape(4, 64, 1)
    store.add(rgb)
    resized = np.asarray(Image.fromarray(rgb).resize((64, 64)))
    assert np.array_equal(store.values(0), official_algorithm(resized))
    assert store.values(0).dtype == np.float32


def test_store_reads_a_video_and_keeps_its_timestamps(make_video):
    video = make_video("clip.mp4", [i * 50 for i in range(8)])
    store = FrameStore.from_video(video, 32, 8)
    assert (len(store), store.height, store.width) == (8, 48, 64)
    assert [t.relative_time_us for t in store.times] == [i * 50000 for i in range(8)]
    with pytest.raises(IndexError):
        store.values(8)
    with pytest.raises(ValueError):
        FrameStore.from_video(video, 32, 9)


def test_mask_runs_encode_like_pycocotools():
    rng = np.random.default_rng(2)
    for density in (0.0, 0.05, 0.5, 0.95, 1.0):
        mask = rng.random((37, 53)) < density
        ours = masks.encode(track.mask_runs(mask), 37, 53)
        theirs = coco.encode(np.asfortranarray(mask.astype(np.uint8)))
        assert ours == theirs["counts"].decode()


def test_mask_runs_at_the_borders_and_across_columns():
    for rows, columns in (
        (slice(0, 37), slice(0, 53)),  # everything: one run
        (slice(30, 37), slice(0, 1)),  # bottom of the first column
        (slice(0, 3), slice(52, 53)),  # top of the last column
        (slice(0, 37), slice(10, 13)),  # full columns join into one run
        (slice(5, 9), slice(20, 41)),
    ):
        mask = np.zeros((37, 53), bool)
        mask[rows, columns] = True
        theirs = coco.encode(np.asfortranarray(mask.astype(np.uint8)))
        assert masks.encode(track.mask_runs(mask), 37, 53) == theirs["counts"].decode()


def test_workers_wait_for_setup(tmp_path, make_video, fake_model):
    ready = tmp_path / "ready.json"
    run_phase3.tell_workers(ready, {"producer": {"name": "late", "revision": "1"}})
    job, _ = make_job(tmp_path, make_video, targets=[2001], wait_for=str(ready))
    del job["producer"]
    track.run_job(job)
    header = predictions.read(Path(job["out"]) / "t1_2001.jsonl")[0]
    assert header["producer"] == {"name": "late", "revision": "1"}


def test_workers_stop_when_setup_fails(tmp_path):
    ready = tmp_path / "ready.json"
    run_phase3.tell_workers(ready, {"abort": "loader differs"})
    with pytest.raises(RuntimeError, match="loader differs"):
        track.wait_for(ready, time.time() + 5)
    with pytest.raises(TimeoutError):
        track.wait_for(tmp_path / "never.json", 0)


def test_prompt_box_is_corners():
    assert track.prompt_box({"prompt_box_xywh": [3, 4, 10, 20]}) == [3, 4, 13, 24]


def test_journal_drops_a_cut_off_line(tmp_path):
    path = tmp_path / "j.jsonl"
    path.write_text('{"frame":0,"status":"not_visible_prediction"}\n{"frame":1,"st')
    assert list(journal.read(path)) == [0]
    assert journal.read(tmp_path / "missing") == {}


def test_job_writes_valid_prediction_files(tmp_path, make_video, fake_model):
    job, record = make_job(tmp_path, make_video)
    stats = track.run_job(job)
    assert [u["frames_done"] for u in stats["units"]] == [8, 8]
    assert fake_model[0] == ("prompt", 3, [10.0, 12.0, 30.0, 27.0])
    path = Path(job["out"]) / "t1_2001.jsonl"
    header, records = predictions.read(path)
    frames = predictions.validate(
        header,
        records,
        expected=dataset.expected_header(
            dataset.load_manifest(job["manifest"])[1], record, record["targets"][0]
        ),
        frame_count=8,
        height=48,
        width=64,
    )
    assert header["target_source"] == "manual_prompt"
    assert statuses(path) == ["visible_prediction", "not_visible_prediction"] * 4
    assert masks.bounding_box(frames[0].runs, 48) == [10, 12, 20, 15]


def test_frames_are_tracked_forward_then_backward(tmp_path, make_video, fake_model):
    job, _ = make_job(tmp_path, make_video, targets=[2001])
    track.run_job(job)
    lines = (Path(job["out"]) / "t1_2001.journal.jsonl").read_text().splitlines()
    assert [json.loads(line)["frame"] for line in lines] == [3, 4, 5, 6, 7, 2, 1, 0]


def test_time_limit_keeps_finished_frames(tmp_path, make_video, fake_model):
    job, _ = make_job(tmp_path, make_video)

    class Slow(track.Sam2Tracker):
        def track(self, *args):
            for count, item in enumerate(super().track(*args), 1):
                if count == 3:
                    job["deadline"] = 0  # the limit passes during this frame
                yield item

    stats = track.run_job(job, Slow)
    assert stats["units"][0]["stopped_at_time_limit"]
    assert [s["mask_track_id"] for s in stats["skipped"]] == [2002]
    found = statuses(Path(job["out"]) / "t1_2001.jsonl")
    assert found.count("not_processed") == 5
    assert found[3:6] != ["not_processed"] * 3


def test_one_failing_target_does_not_stop_the_rest(tmp_path, make_video, fake_model):
    job, _ = make_job(tmp_path, make_video)
    seen = []

    class Breaks(track.Sam2Tracker):
        def track(self, *args):
            seen.append(args)
            if len(seen) == 1:
                raise RuntimeError("boom")
            yield from super().track(*args)

    stats = track.run_job(job, Breaks)
    assert [f["mask_track_id"] for f in stats["failed"]] == [2001]
    assert [u["mask_track_id"] for u in stats["units"]] == [2002]
    assert (Path(job["out"]) / "t1_2002.jsonl").exists()


def test_recover_builds_a_file_from_the_journal(tmp_path, make_video, fake_model):
    job, record = make_job(tmp_path, make_video)
    track.run_job(job)
    out = Path(job["out"])
    (out / "t1_2001.jsonl").unlink()  # as if the worker died before writing it
    run = types.SimpleNamespace(out=out, producer=job["producer"], summary={})
    run_phase3.recover(run, [record])
    assert run.summary["recovered_from_journal"] == ["t1_2001.jsonl"]
    assert statuses(out / "t1_2001.jsonl") == statuses(out / "t1_2002.jsonl")


def test_probe_compares_precisions(tmp_path, make_video, fake_model):
    job, _ = make_job(
        tmp_path,
        make_video,
        probe=True,
        targets=[2001],
        precisions=["float16", "float32"],
        max_forward=2,
        max_backward=1,
    )
    stats = track.run_job(job)
    assert [u["frames_done"] for u in stats["units"]] == [4, 4]
    assert stats["precision_agreement"][0]["mean_iou"] == 1.0
    assert stats["precision_agreement"][0]["presence_differs"] == 0
    assert not list(Path(job["out"]).glob("t1_*.jsonl"))


def test_loader_check_detects_a_difference(fake_model):
    def loader(shift):
        def official(folder):
            names = sorted(os.listdir(folder), key=lambda p: int(p.split(".")[0]))
            out = []
            for name in names:
                image = Image.open(os.path.join(folder, name))
                array = np.asarray(image.convert("RGB").resize((1024, 1024)))
                out.append(official_algorithm(array) + shift)
            return Tensor(np.stack(out)), image.size[1], image.size[0]

        return official

    assert check_loader.run(loader(np.float32(0)))["equal"]
    assert not check_loader.run(loader(np.float32(1e-3)))["equal"]
