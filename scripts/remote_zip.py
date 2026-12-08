"""List or extract single members of a remote ZIP using HTTP range requests.

Standard library only. Usage:
    python -I remote_zip.py list URL [FILTER]
    python -I remote_zip.py get  URL MEMBER OUT_DIR [--max-mib N]
"""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

CHUNK = 1 << 20  # read-ahead size


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP that counts the bytes it transfers."""

    def __init__(self, url):
        self.url = url
        self.pos = 0
        self.transferred = 0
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
        with urllib.request.urlopen(request, timeout=300) as response:
            if response.status != 206:
                raise RuntimeError("server ignored the Range header; aborting")
            data = response.read()
        self.transferred += len(data)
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
            end = min(start + max(n - len(kept), CHUNK), self.size) - 1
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
            with archive.open(info) as source, open(target, "wb") as sink:
                while block := source.read(CHUNK):
                    sink.write(block)
            print(f"wrote {target} ({target.stat().st_size} bytes, CRC checked)")
        else:
            raise SystemExit(f"unknown command: {command}")
    print(f"transferred_bytes={remote.transferred} archive_bytes={remote.size}")


if __name__ == "__main__":
    main()
