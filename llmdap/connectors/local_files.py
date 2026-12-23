"""Example connector: text files in a local folder.

Useful for tests and as a template for new connectors. The identifier is the file name;
search matches the query against file names and contents (case-insensitive).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from llmdap.connectors.base import SourceRecord
from llmdap.core.registry import connectors


@connectors.register("local_files")
class LocalFilesConnector:
    name = "local_files"

    def __init__(self, folder: str | Path = ".", pattern: str = "*.txt", encoding: str = "utf-8"):
        self.folder = Path(folder)
        self.pattern = pattern
        self.encoding = encoding

    def _record(self, path: Path, with_text: bool = True) -> SourceRecord:
        return SourceRecord(
            identifier=path.name,
            source=self.name,
            title=path.stem,
            url=path.resolve().as_uri(),
            text=path.read_text(encoding=self.encoding, errors="replace") if with_text else None,
            metadata={"size": path.stat().st_size},
        )

    def search(self, query: str, limit: int = 10) -> Iterator[SourceRecord]:
        q = query.lower()
        found = 0
        for path in sorted(self.folder.glob(self.pattern)):
            if found >= limit:
                return
            if q in path.name.lower() or q in path.read_text(encoding=self.encoding, errors="replace").lower():
                found += 1
                yield self._record(path, with_text=False)

    def fetch(self, identifier: str) -> SourceRecord:
        path = self.folder / identifier
        if path.parent.resolve() != self.folder.resolve() or not path.is_file():
            raise KeyError(f"no file '{identifier}' in {self.folder}")
        return self._record(path)
