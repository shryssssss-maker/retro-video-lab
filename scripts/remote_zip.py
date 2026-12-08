"""List or extract single members of a remote ZIP using HTTP range requests.

Standard library only. Usage:
    python -I remote_zip.py list URL [FILTER]
    python -I remote_zip.py get  URL MEMBER OUT_DIR [--max-mib N]
"""

import io
import struct
import sys
import threading
import urllib.request
import zipfile
import zlib
from pathlib import Path

CHUNK = 1 << 20  # read-ahead size


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP that counts the bytes it transfers."""

    def __init__(self, url, chunk=CHUNK):
        self.url = url
        self.chunk = chunk
        self.pos = 0
        self.transferred = 0
        self.lock = threading.Lock()
        self.buf_start = 0
        self.buf = b""
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _fetch(self, start, end):
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}"}
        )
        for attempt in range(1, 5):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206:
                        raise RuntimeError("server ignored the Range header; aborting")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise OSError("short read")
                break
            except OSError:
                if attempt == 4:
                    raise
        with self.lock:
            self.transferred += len(data)
        return data

    def member_bytes(self, info):
        """Fetch one stored or deflated member without moving the file position.

        Safe to call from several threads. The CRC is checked.
        """
        start = info.header_offset
        # 30-byte local header, then name and extra field of at most a few hundred bytes.
        guess = 30 + len(info.filename.encode()) + 256 + info.compress_size
        raw = self._fetch(start, min(start + guess, self.size) - 1)
        if raw[:4] != b"PK\x03\x04":
            raise zipfile.BadZipFile(f"no local header for {info.filename}")
        name_len, extra_len = struct.unpack("<HH", raw[26:30])
        begin = 30 + name_len + extra_len
        missing = begin + info.compress_size - len(raw)
        if missing > 0:
            raw += self._fetch(start + len(raw), start + len(raw) + missing - 1)
        data = raw[begin : begin + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -zlib.MAX_WBITS)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise zipfile.BadZipFile(f"unsupported compression in {info.filename}")
        if zlib.crc32(data) != info.CRC:
            raise zipfile.BadZipFile(f"CRC mismatch for {info.filename}")
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        offset = self.pos - self.buf_start
        if offset < 0 or offset + n > len(self.buf):
            # Keep what is already buffered so no byte is transferred twice.
            kept = self.buf[offset:] if 0 <= offset < len(self.buf) else b""
            start = self.pos + len(kept)
            end = min(start + max(n - len(kept), self.chunk), self.size) - 1
            self.buf_start, self.buf = self.pos, kept + self._fetch(start, end)
            offset = 0
        self.pos += n
        return self.buf[offset : offset + n]


def main():
    command, url = sys.argv[1], sys.argv[2]
    remote = HttpRangeFile(url)
    with zipfile.ZipFile(remote) as archive:
        if command == "list":
            needle = sys.argv[3] if len(sys.argv) > 3 else ""
            infos = archive.infolist()
            hits = [i for i in infos if needle in i.filename]
            print(f"members={len(infos)} matching={len(hits)}")
            for info in hits[:12]:
                print(
                    f"{info.filename}\tcompressed={info.compress_size}"
                    f"\tsize={info.file_size}\tmethod={info.compress_type}"
                )
        elif command == "get":
            member, out_dir = sys.argv[3], Path(sys.argv[4])
            limit = 400
            if "--max-mib" in sys.argv:
                limit = int(sys.argv[sys.argv.index("--max-mib") + 1])
            info = archive.getinfo(member)
            if info.compress_size > limit * (1 << 20):
                raise SystemExit(
                    f"member is {info.compress_size / (1 << 20):.1f} MiB, "
                    f"over the {limit} MiB limit"
                )
            out_dir.mkdir(parents=True, exist_ok=True)
            # Flatten to the file name so archive paths cannot escape out_dir.
            target = out_dir / Path(member).name
            # A half-fetched file must never appear under its final name.
            partial = target.with_name(target.name + ".part")
            with archive.open(info) as source, open(partial, "wb") as sink:
                while block := source.read(CHUNK):
                    sink.write(block)
            partial.replace(target)
            print(f"wrote {target} ({target.stat().st_size} bytes, CRC checked)")
        else:
            raise SystemExit(f"unknown command: {command}")
    print(f"transferred_bytes={remote.transferred} archive_bytes={remote.size}")


if __name__ == "__main__":
    main()
