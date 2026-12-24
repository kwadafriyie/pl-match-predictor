"""Where output files are kept.

Other code uses storage paths like "2627/gw17/file.csv" (always with forward
slashes) and never needs to know where the files physically are.
"""

import os
from pathlib import Path
from typing import Protocol

from epl.data.download import write_atomic

ROOT_ENV_VAR = "EPL_STORAGE_ROOT"
DEFAULT_ROOT = "predictions"


class Storage(Protocol):
    """What every kind of storage must provide."""

    def write_bytes(self, path: str, data: bytes) -> str:
        """Save `data`, replacing any existing file. Returns the full
        location, for showing to the user."""

    def read_bytes(self, path: str) -> bytes:
        """Return a file's contents, or raise FileNotFoundError."""

    def exists(self, path: str) -> bool:
        """Return whether a file exists at `path`."""

    def list(self, prefix: str = "") -> list[str]:
        """Return the sorted paths of all files whose path starts with `prefix`."""


class LocalStorage:
    """Storage in a folder on this computer. The folder is created on the
    first write."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _locate(self, path: str) -> Path:
        """Return the real file for `path`, or raise ValueError if it would
        be outside the root."""
        full = self.root / path
        root = self.root.resolve()
        if full.resolve() == root or not full.resolve().is_relative_to(root):
            raise ValueError(f"{path!r} is not a file path inside the storage root")
        return full

    def write_bytes(self, path: str, data: bytes) -> str:
        full = self._locate(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(full, data)
        return str(full)

    def read_bytes(self, path: str) -> bytes:
        return self._locate(path).read_bytes()

    def exists(self, path: str) -> bool:
        return self._locate(path).is_file()

    def list(self, prefix: str = "") -> list[str]:
        paths = (
            p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()
        )
        return sorted(p for p in paths if p.startswith(prefix))


def default_storage() -> Storage:
    """Return storage rooted at EPL_STORAGE_ROOT, or predictions/ if unset.

    A relative root is relative to the working directory (the repo root).
    """
    return LocalStorage(os.environ.get(ROOT_ENV_VAR) or DEFAULT_ROOT)
