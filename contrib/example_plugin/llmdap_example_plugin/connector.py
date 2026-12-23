"""A connector with a few fixed records, standing in for a real source API.

A real connector would call the source's API in search() and fetch() (with the API key from
an environment variable) and map the answer to SourceRecord.
"""
from __future__ import annotations

from typing import Iterator, Optional

from llmdap.connectors.base import SourceRecord

RECORDS = {
    "ex-1": SourceRecord("ex-1", "example_static", title="Sea surface temperature, Norwegian Sea 2020",
                         text="Daily sea surface temperature measured by buoys in the Norwegian Sea in 2020.",
                         metadata={"keywords": ["ocean", "temperature"]}),
    "ex-2": SourceRecord("ex-2", "example_static", title="RNA-seq of mouse liver",
                         text="RNA sequencing of liver tissue from 12 mice, comparing two diets.",
                         metadata={"keywords": ["transcriptomics"]}),
}


class StaticConnector:
    name = "example_static"

    def __init__(self, records: Optional[dict[str, SourceRecord]] = None):
        self.records = records if records is not None else RECORDS

    def search(self, query: str, limit: int = 10) -> Iterator[SourceRecord]:
        q = query.lower()
        hits = [r for r in self.records.values() if q in (r.title or "").lower() or q in (r.text or "").lower()]
        yield from hits[:limit]

    def fetch(self, identifier: str) -> SourceRecord:
        if identifier not in self.records:
            raise KeyError(identifier)
        return self.records[identifier]
