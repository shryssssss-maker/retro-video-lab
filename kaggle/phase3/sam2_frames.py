"""Frame store for SAM 2: keeps resized 8-bit frames, converts one on request.

SAM 2's JPEG loader (sam2/utils/misc.py at the pinned commit) resizes with PIL,
divides by 255, normalises, and holds every frame as float32. This store does
the same resize once and returns the same float32 values one frame at a time.
check_loader.py compares the two. torch is imported only when a frame is asked.
"""

import os

import numpy as np
from PIL import Image

IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


def lookup_table():
    """Normalised float32 value of every 8-bit input, per channel."""
    # float64 division, then float32: how the official loader stores it.
    scaled = (np.arange(256, dtype=np.uint8) / 255.0).astype(np.float32)
    table = np.empty((3, 256), np.float32)
    for channel in range(3):
        mean, std = np.float32(IMG_MEAN[channel]), np.float32(IMG_STD[channel])
        table[channel] = (scaled - mean) / std
    return table


class FrameStore:
    def __init__(self, count, size):
        shape = (count, 3, size, size)
        # On a machine short of RAM the same bytes can live in a scratch file.
        scratch = os.environ.get("FRAME_FILE")
        if scratch:
            self.data = np.memmap(scratch, np.uint8, "w+", shape=shape)
        else:
            self.data = np.empty(shape, np.uint8)
        self.size = size
        self.table = lookup_table()
        self.filled = 0
        self.times = []
        self.height = self.width = None

    def add(self, rgb, time=None):
        """Add one frame given as a height x width x 3 uint8 RGB array."""
        height, width = rgb.shape[:2]
        if self.height is None:
            self.height, self.width = height, width
        elif (height, width) != (self.height, self.width):
            raise ValueError("frame size changed")
        resized = Image.fromarray(rgb).resize((self.size, self.size))
        self.data[self.filled] = np.asarray(resized).transpose(2, 0, 1)
        self.times.append(time)
        self.filled += 1

    def values(self, index):
        """The normalised 3 x size x size float32 array of one frame."""
        if not 0 <= index < self.filled:
            raise IndexError(index)
        frame = self.data[index]
        out = np.empty(frame.shape, np.float32)
        for channel in range(3):
            # 8-bit indices are always in range; "clip" only skips the check.
            np.take(self.table[channel], frame[channel], out=out[channel], mode="clip")
        return out

    def __len__(self):
        return self.filled

    def __getitem__(self, index):
        import torch

        return torch.from_numpy(self.values(index))

    @classmethod
    def from_video(cls, path, size, count):
        """Decode the first `count` frames of a video, keeping their timestamps."""
        from retro import media  # needs PyAV; JPEG-folder users do not

        store = cls(count, size)
        for time, frame in media.frames(path):
            if time.frame_index >= count:
                break
            store.add(frame.to_ndarray(format="rgb24"), time)
        if len(store) != count:
            raise ValueError(f"video has {len(store)} frames, expected {count}")
        return store
