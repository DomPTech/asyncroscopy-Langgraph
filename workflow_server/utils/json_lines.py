"""Files of JSON lines that several threads and programs can add to at the same time."""

import json
import os
import threading
from pathlib import Path
from typing import Any

Line = dict[str, Any]

locks: dict[Path, threading.Lock] = {}
locks_lock = threading.Lock()


def append(path: Path, line: Line) -> None:
    """Add one line. The file is opened for appending each time, so lines of other programs are not overwritten."""
    data = (json.dumps(line, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    with locks_lock:
        lock = locks.setdefault(path, threading.Lock())
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
        try:
            while data:
                data = data[os.write(handle, data) :]
        finally:
            os.close(handle)


def read(path: Path) -> list[Line]:
    """The lines of a file, or none when there is no file."""
    if not path.exists():
        return []
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]
