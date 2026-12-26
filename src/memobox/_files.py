"""Local file primitives shared by the store and offline evaluation scripts."""

from __future__ import annotations

import errno
import json
import math
import os
import stat
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

if os.name == "nt":
    import msvcrt

LOCK_TIMEOUT_SECONDS = 30.0


class JSONSchemaError(ValueError):
    """Decoded data has the wrong shape or field types for a record."""


def load_json(text: str) -> Any:
    # Let syntax errors take precedence so mixed JSON/text readers can fall
    # back to prose. Track every number, even in a duplicate key's first value.
    nonfinite = False

    def parse_float(token: str) -> float:
        nonlocal nonfinite
        value = float(token)
        if not math.isfinite(value):
            nonfinite = True
        return value

    # parse_float also catches finite-looking exponents that overflow a float.
    parsed = json.loads(text, parse_constant=parse_float, parse_float=parse_float)
    if nonfinite:
        raise ValueError("Non-finite JSON number")
    return parsed


def reject_link(path: Path) -> None:
    if path.is_symlink():
        raise OSError(f"File must not be a symlink: {path}")


def _lock_file(fd: int, read_only: bool) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_SH if read_only else fcntl.LOCK_EX)
        return

    # Windows permits locking a range beyond EOF. Never write an initial byte.
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out acquiring file lock") from exc
            time.sleep(0.05)


@contextmanager
def file_lock(path: Path, *, read_only: bool = False) -> Iterator[None]:
    reject_link(path)
    flags = os.O_RDONLY if read_only else os.O_RDWR | os.O_CREAT
    try:
        fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except FileNotFoundError:
        if not read_only:
            raise
        # A read-only copy may have no lock file. Never create one for reads.
        yield
        return
    try:
        _lock_file(fd, read_only)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            else:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


def fsync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write(path: Path, data: bytes, *, mode: int | None = None) -> None:
    reject_link(path)
    if mode is None and path.exists():
        mode = stat.S_IMODE(path.stat().st_mode)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            if os.name != "nt" and mode is not None:
                os.fchmod(fd, mode & 0o777)
            os.fsync(fd)
        os.replace(name, path)
        fsync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)
