"""Binary masks as COCO compressed run-length encoding. Standard library only.

A mask is held as a sorted list of foreground [start, end) offsets in
column-major order (offset = x * height + y).
"""


def decode_counts(encoded):
    """Decode a COCO compressed RLE string into run lengths."""
    counts, i = [], 0
    while i < len(encoded):
        value, shift, more = 0, 0, True
        while more:
            c = ord(encoded[i]) - 48
            value |= (c & 0x1F) << shift
            more = bool(c & 0x20)
            i += 1
            shift += 5
            if not more and c & 0x10:
                value |= -1 << shift
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def encode_counts(counts):
    """Inverse of decode_counts."""
    out = []
    for index, value in enumerate(counts):
        if index > 2:
            value -= counts[index - 2]
        more = True
        while more:
            c = value & 0x1F
            value >>= 5
            more = value != -1 if c & 0x10 else value != 0
            out.append(chr((c | 0x20 if more else c) + 48))
    return "".join(out)


def intervals(counts):
    """Foreground runs and total length of a list of run lengths."""
    position, out = 0, []
    for index, run in enumerate(counts):
        if index % 2 and run:
            out.append((position, position + run))
        position += run
    return out, position


def decode(encoded, height, width):
    """Foreground runs of an encoded mask; ValueError unless it fits the frame."""
    try:
        counts = decode_counts(encoded)
    except (IndexError, TypeError) as error:
        raise ValueError("malformed run-length string") from error
    if any(count < 0 for count in counts) or sum(counts) != height * width:
        raise ValueError(f"mask does not cover {width}x{height} pixels")
    return intervals(counts)[0]


def encode(runs, height, width):
    """COCO compressed RLE of sorted, non-touching runs."""
    counts, position = [], 0
    for start, end in runs:
        counts += (start - position, end - start)
        position = end
    if position < height * width:
        counts.append(height * width - position)
    return encode_counts(counts)


def area(runs):
    return sum(end - start for start, end in runs)


def intersection(a, b):
    """Number of pixels in both masks."""
    i = j = total = 0
    while i < len(a) and j < len(b):
        low = max(a[i][0], b[j][0])
        high = min(a[i][1], b[j][1])
        if high > low:
            total += high - low
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def bounding_box(runs, height):
    """Tight [x, y, width, height] of a non-empty mask."""
    xs, ys = [], []
    for start, end in runs:
        first, last = start // height, (end - 1) // height
        xs += (first, last)
        if first == last:
            ys += (start % height, (end - 1) % height)
        else:
            ys += (0, height - 1)
    return [min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1]
