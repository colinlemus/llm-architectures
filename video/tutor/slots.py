"""At most N full renders at once across processes (parallel agents share one machine).

A slot is a lock file held with the operating system's own file lock, so a crashed render frees its slot
automatically. The lock module is chosen when a slot is taken, not at import: fcntl exists only on macOS and
Linux, msvcrt only on Windows, and importing this module (every video command does) must work on both.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager


def _lockers():
    """(try_lock(fd) -> bool, unlock(fd)) for this platform."""
    try:
        import fcntl
    except ImportError:
        fcntl = None
    if fcntl is not None:
        def try_lock(fd):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False

        return try_lock, lambda fd: fcntl.flock(fd, fcntl.LOCK_UN)
    try:
        import msvcrt
    except ImportError:
        raise RuntimeError("no file locking on this platform (neither fcntl nor msvcrt); "
                           "render one episode at a time without the slot lock") from None

    def try_lock(fd):                 # lock the first byte; Windows reports a held lock as EACCES
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except PermissionError:
            return False

    def unlock(fd):
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

    return try_lock, unlock


@contextmanager
def render_slot(lock_dir: str, n: int = 4, wait: float = 6 * 3600, poll: float = 5.0):
    """Hold one of n slot files. Waits up to `wait` seconds, then raises TimeoutError."""
    if n < 1:
        raise ValueError("n must be at least 1")
    try_lock, unlock = _lockers()
    os.makedirs(lock_dir, exist_ok=True)
    deadline, said = time.time() + wait, False
    while True:
        for i in range(n):
            # os.open, not open(..., "w"): never truncate a file another process holds a lock on
            fd = os.open(os.path.join(lock_dir, f"slot{i}.lock"), os.O_RDWR | os.O_CREAT, 0o644)
            if not try_lock(fd):
                os.close(fd)
                continue
            try:
                yield i
            finally:
                unlock(fd)
                os.close(fd)
            return
        if time.time() >= deadline:
            raise TimeoutError(f"no free render slot in {lock_dir} after {wait:.0f} s")
        if not said:
            print(f"NOTE: all {n} render slots busy, waiting ...")
            said = True
        time.sleep(poll)
