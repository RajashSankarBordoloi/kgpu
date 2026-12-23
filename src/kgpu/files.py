"""Writing kgpu's own files safely when several kgpu commands run at once, or one is killed halfway."""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

# Windows refuses to replace a file for the moment another process has it open, and to open one that is being replaced.
BUSY_TRIES = 40
LOCK_TRIES = 200
WAIT_S = 0.05


def replace_file(new: Path, path: Path) -> None:
    _patiently(lambda: os.replace(new, path))


def read_file(path: Path) -> str:
    """The text of a file that another kgpu command may replace right now."""
    return _patiently(path.read_bytes).decode("utf-8", errors="replace").replace("\r\n", "\n")


def _patiently(action: Callable[[], T]) -> T:
    for attempt in range(BUSY_TRIES):
        try:
            return action()
        except PermissionError:
            if attempt == BUSY_TRIES - 1:
                raise
            time.sleep(WAIT_S)
    raise AssertionError("unreachable")


def atomic_write_text(path: Path, text: str) -> None:
    """All of it or nothing: a reader never sees half a file, also after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        replace_file(Path(tmp), path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """One process at a time. The operating system frees the lock when its process ends, however it ends. Where a
    file system has no locks (some network drives), or another process holds it for very long, go on without."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        held = _take(fh.fileno())
        try:
            yield
        finally:
            if held:
                _release(fh.fileno())


def _take(fd: int) -> bool:
    for _ in range(LOCK_TRIES):
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except (BlockingIOError, PermissionError):
            time.sleep(WAIT_S)
        except OSError:
            return False
    return False


def _release(fd: int) -> None:
    with contextlib.suppress(OSError):
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
