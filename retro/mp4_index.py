"""Presentation times read from an MP4's sample tables, without FFmpeg.

Used only to check the decoder's timestamps independently. It handles the
stts, ctts and elst tables of an ordinary (not fragmented) MP4 with one video
track, any leading empty edits and at most one other edit.
"""

import mmap
import struct
from fractions import Fraction


def _boxes(data, start, end):
    while start + 8 <= end:
        size, kind = struct.unpack(">I4s", data[start : start + 8])
        header = 8
        if size == 1:
            size, header = struct.unpack(">Q", data[start + 8 : start + 16])[0], 16
        elif size == 0:
            size = end - start
        if size < header:
            raise ValueError("bad box size")
        yield kind, start + header, start + size
        start += size


def _find(data, span, kind):
    return [(s, e) for k, s, e in _boxes(data, *span) if k == kind]


def _table(data, span, entry_format):
    count = struct.unpack(">I", data[span[0] + 4 : span[0] + 8])[0]
    size = struct.calcsize(entry_format)
    first = span[0] + 8
    return [
        struct.unpack(entry_format, data[first + size * n : first + size * (n + 1)])
        for n in range(count)
    ]


def _timescale(data, span):
    """Timescale field of an mvhd or mdhd box."""
    offset = 20 if data[span[0]] == 1 else 12
    return struct.unpack(">I", data[span[0] + offset : span[0] + offset + 4])[0]


def _read(data):
    (moov,) = _find(data, (0, len(data)), b"moov")
    (mvhd,) = _find(data, moov, b"mvhd")
    for trak in _find(data, moov, b"trak"):
        (mdia,) = _find(data, trak, b"mdia")
        (hdlr,) = _find(data, mdia, b"hdlr")
        if data[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
            continue
        (mdhd,) = _find(data, mdia, b"mdhd")
        (minf,) = _find(data, mdia, b"minf")
        (stbl,) = _find(data, minf, b"stbl")
        (stts,) = _find(data, stbl, b"stts")
        offsets = []
        for ctts in _find(data, stbl, b"ctts"):
            offsets = _table(data, ctts, ">Ii" if data[ctts[0]] == 1 else ">II")
        edits = []
        for edts in _find(data, trak, b"edts"):
            for elst in _find(data, edts, b"elst"):
                layout = ">QqI" if data[elst[0]] == 1 else ">IiI"
                edits = _table(data, elst, layout)
        return {
            "movie_timescale": _timescale(data, mvhd),
            "timescale": _timescale(data, mdhd),
            "durations": _table(data, stts, ">II"),
            "offsets": offsets,
            "edits": edits,
        }
    raise ValueError("no video track")


def video_tables(path):
    with open(path, "rb") as file:
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _read(data)


def presentation_times(path):
    """Sorted presentation times in seconds (Fraction), one per presented frame."""
    tables = video_tables(path)
    decode_times, clock = [], 0
    for count, duration in tables["durations"]:
        for _ in range(count):
            decode_times.append(clock)
            clock += duration
    offsets = [offset for count, offset in tables["offsets"] for _ in range(count)]
    offsets = offsets or [0] * len(decode_times)
    if len(offsets) != len(decode_times):
        raise ValueError("stts and ctts describe different sample counts")
    delay, media_start, edited = Fraction(0), 0, False
    for duration, media_time, rate in tables["edits"]:
        if media_time == -1 and not edited:
            delay += Fraction(duration, tables["movie_timescale"])
        elif not edited and rate == 0x00010000:
            media_start, edited = media_time, True
        else:
            raise ValueError("unsupported edit list")
    return sorted(
        delay + Fraction(time + offset - media_start, tables["timescale"])
        for time, offset in zip(decode_times, offsets)
        if time + offset >= media_start
    )
