"""At most N full renders at once across processes (parallel agents share one machine)."""
from __future__ import annotations

import fcntl
import os
import time
from contextlib import contextmanager


@contextmanager
def render_slot(lock_dir: str, n: int = 4, wait: float = 6 * 3600, poll: float = 5.0):
    """Hold one of n slot files (flock). Waits up to `wait` seconds, then raises TimeoutError."""
    if n < 1:
        raise ValueError("n must be at least 1")
    os.makedirs(lock_dir, exist_ok=True)
    deadline, said = time.time() + wait, False
    while True:
        for i in range(n):
            fh = open(os.path.join(lock_dir, f"slot{i}.lock"), "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            try:
                yield i
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
            return
        if time.time() >= deadline:
            raise TimeoutError(f"no free render slot in {lock_dir} after {wait:.0f} s")
        if not said:
            print(f"NOTE: all {n} render slots busy, waiting ...")
            said = True
        time.sleep(poll)
