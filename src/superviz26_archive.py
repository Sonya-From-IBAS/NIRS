"""Read the pinned MySQL data members of the Superviz26 archive from cached ranges."""
import csv
import hashlib
import io
import os
import shutil
import struct
import tempfile
import urllib.request
import zipfile
from collections import deque
from contextlib import contextmanager, ExitStack
from pathlib import Path


LOCAL = Path(__file__).resolve().parents[1] / ".local/superviz26"
URL = "https://zenodo.org/records/21068333/files/superviz26.zip?download=1"
SIZE = 2378510564
TAIL_SHA256 = "d38fb09231d01f23b2c31f726e38eb090a89359057b8ffd4b481f5ddbb4995cd"
MEMBERS = {"OurAirports": "superviz26-cd/a.csv", "sakila": "superviz26-cd/b.csv"}


def _range_file(start, end):
    path = LOCAL / f"grouped-{start}-{end}.range"
    if path.exists():
        if path.stat().st_size != end-start:
            raise ValueError("Unexpected cached range size")
        return path
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end-1}",
                                                   "User-Agent": "NIRS-study-data/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}":
            raise ValueError("Source did not return the exact pinned archive range")
        with tempfile.NamedTemporaryFile(dir=LOCAL, delete=False) as target:
            temporary = Path(target.name)
            try:
                shutil.copyfileobj(response, target, 1024*1024)
            except BaseException:
                target.close()
                temporary.unlink(missing_ok=True)
                raise
    try:
        if temporary.stat().st_size != end-start:
            raise ValueError("Incomplete source archive range")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


class _JoinedRange:
    def __init__(self, streams):
        self.streams = deque(streams)

    def read(self, size):
        result = bytearray()
        while self.streams and len(result) < size:
            piece = self.streams[0].read(size-len(result))
            if piece:
                result.extend(piece)
            else:
                self.streams.popleft()
        return bytes(result)

    def seekable(self):
        return False


@contextmanager
def member_rows(app, phase="cd"):
    """Consume the complete ZIP member to validate its CRC against the pinned directory."""
    tail = LOCAL / "zip-tail.bin"
    if hashlib.sha256(tail.read_bytes()).hexdigest() != TAIL_SHA256:
        raise ValueError("Unexpected Superviz26 central directory")
    with zipfile.ZipFile(tail) as directory:
        info = directory.getinfo(MEMBERS[app] if phase == "cd" else f"superviz26-full/{app}.csv")
        offset = info.header_offset + SIZE-tail.stat().st_size
        following = min(item.header_offset + SIZE-tail.stat().st_size for item in directory.infolist()
                        if item.header_offset > info.header_offset)
    prefix = LOCAL / "superviz26.partial"
    with ExitStack() as stack:
        if offset < prefix.stat().st_size:
            raw = stack.enter_context(prefix.open("rb"))
            raw.seek(offset)
            extra_start = prefix.stat().st_size
        else:
            raw = stack.enter_context(_range_file(offset, following).open("rb"))
            extra_start = following
        header = struct.unpack("<IHHHHHIIIHH", raw.read(30))
        if header[0] != 0x04034B50 or raw.read(header[-2]).decode() != info.filename:
            raise ValueError("Local ZIP record does not match pinned member")
        raw.seek(header[-1], 1)
        end = offset + 30 + header[-2] + header[-1] + info.compress_size
        streams = [raw]
        if end > extra_start:
            extra = _range_file(extra_start, end)
            streams.append(stack.enter_context(extra.open("rb")))
        source = _JoinedRange(streams)
        binary = stack.enter_context(zipfile.ZipExtFile(source, "r", info))
        csv.field_size_limit(16 * 1024 * 1024)
        text = stack.enter_context(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
        yield csv.DictReader(text), info
