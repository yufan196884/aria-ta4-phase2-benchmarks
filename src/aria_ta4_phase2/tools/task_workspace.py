"""Attempt-local files exposed through a deliberately tiny MCP filesystem."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import tempfile
from threading import RLock

MAX_FILE_BYTES = 100_000
MAX_READ_BYTES = 16_000
EDITABLE = ("solution.lean", "scratch.lean")


def atomic_write(path: Path, content: str) -> None:
    data = content.encode("utf-8")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds {MAX_FILE_BYTES} UTF-8 bytes")
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".edit-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def initialize_workspace(attempt_root: Path, original: str) -> Path:
    attempt_root.mkdir(mode=0o700, parents=True, exist_ok=False)
    workspace = attempt_root / "workspace"
    workspace.mkdir(mode=0o700)
    atomic_write(workspace / "solution.lean", original)
    atomic_write(workspace / "scratch.lean", "")
    return workspace


class WorkspaceFiles:
    """Only two fixed filenames; no directory traversal or artifact access.

    The runner owns the directory, native filesystem and shell tools are disabled.
    This is tool-level isolation, not an OS sandbox for arbitrary local processes.
    """
    def __init__(self, root: Path):
        self.root = Path(root)
        if not self.root.is_absolute():
            self.root = self.root.absolute()
        if self.root.resolve() != self.root or not self.root.is_dir():
            raise ValueError("Workspace must be a real directory, not a symlink")
        self.lock = RLock()

    def path(self, name: str) -> Path:
        if name not in EDITABLE:
            raise ValueError("Only solution.lean and scratch.lean are accessible")
        path = self.root / name
        if self.root.resolve() != self.root:
            raise ValueError("Workspace symlinks are not allowed")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Only regular, non-linked files are allowed")
        if info.st_size > MAX_FILE_BYTES:
            raise ValueError("File is oversized")
        return path

    def read(self, name: str) -> str:
        with self.lock:
            path = self.path(name)
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Only regular, non-linked files are allowed")
                data = stream.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise ValueError("File is oversized")
            return data.decode("utf-8")

    def write(self, name: str, content: str) -> None:
        with self.lock:
            atomic_write(self.path(name), content)

    def list_files(self) -> list[dict]:
        with self.lock:
            return [{"path": name, "bytes": self.path(name).stat().st_size,
                     "lines": len(self.read(name).splitlines())} for name in EDITABLE]

    def read_lines(self, name: str, start: int = 1, end: int | None = None) -> dict:
        with self.lock:
            lines = self.read(name).splitlines(keepends=True)
        if end is None:
            end = max(1, len(lines))
        if start < 1 or end < start or end > max(1, len(lines)):
            raise ValueError("Use 1-based inclusive line ranges within the file")
        content = "".join(lines[start-1:end])
        if len(content.encode("utf-8")) > MAX_READ_BYTES:
            raise ValueError("Read range too large; request fewer lines")
        return {"path": name, "start_line": start, "end_line": end, "content": content}

    def replace(self, name: str, old: str, new: str) -> None:
        with self.lock:
            source = self.read(name)
            first = source.find(old)
            if not old or first < 0 or source.find(old, first + 1) >= 0:
                raise ValueError("old_text must match exactly once; read a narrower unique excerpt")
            self.write(name, source[:first] + new + source[first+len(old):])

    def insert(self, name: str, line: int, content: str) -> None:
        with self.lock:
            lines = self.read(name).splitlines(keepends=True)
            if not 1 <= line <= len(lines) + 1:
                raise ValueError("Insert before a 1-based line, or at line count + 1")
            if content:
                if line > 1 and not lines[line-2].endswith(("\n", "\r")):
                    lines[line-2] += "\n"
                if not content.endswith(("\n", "\r")):
                    content += "\n"
                lines.insert(line-1, content)
            self.write(name, "".join(lines))
