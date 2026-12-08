"""Source timestamps: integer PTS in a rational time base. Standard library only."""

import math
from dataclasses import dataclass
from fractions import Fraction


class TimestampError(ValueError):
    """Timestamps that cannot be trusted or reconstructed."""


@dataclass(frozen=True)
class FrameTime:
    frame_index: int
    pts: int
    time_base: Fraction
    relative_time_us: int
    timestamp_quality: str  # "pts" or "estimated"


def relative_us(pts, first_pts, time_base):
    """Microseconds since the first presented frame, rounded to the nearest."""
    value = Fraction(pts - first_pts) * time_base * 1_000_000
    return math.floor(value + Fraction(1, 2))


class Timeline:
    """Turns the PTS of successive presented frames into FrameTime records.

    A missing PTS is estimated from the previous frame and the nominal rate,
    and marked "estimated". It is an error for the first frame, without a
    nominal rate, or if time does not move forward.
    """

    def __init__(self, time_base, nominal_rate=None):
        self.time_base = Fraction(time_base)
        self.nominal_rate = Fraction(nominal_rate) if nominal_rate else None
        self.count = 0
        self.first = self.previous = None

    def add(self, pts):
        quality = "pts"
        if pts is None:
            if self.previous is None or self.nominal_rate is None:
                raise TimestampError(f"frame {self.count} has no timestamp")
            pts = self.previous + round(1 / (self.nominal_rate * self.time_base))
            quality = "estimated"
        if self.previous is not None and pts <= self.previous:
            raise TimestampError(f"timestamp does not increase at frame {self.count}")
        if self.first is None:
            self.first = pts
        self.previous = pts
        record = FrameTime(
            self.count,
            pts,
            self.time_base,
            relative_us(pts, self.first, self.time_base),
            quality,
        )
        self.count += 1
        return record
