"""The connector interface: how LLMDap gets documents and their metadata from a source.

A connector wraps one source (a repository API such as OpenAIRE, Zenodo or an OAI-PMH
endpoint, a PDF folder, ...). It returns SourceRecord objects. The profiler fills a metadata
schema from record.text; the record keeps the source's own metadata for later mapping.

This is the E1 stub of a shared contract (plan section 4). SourceRecord is deliberately
small; the CDIF-based record model of E3 and the connectors of E5 build on it. Changes to
these classes need an issue and a decision record (docs/decisions/).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol, runtime_checkable


@dataclass
class SourceRecord:
    identifier: str                 # unique within the source, e.g. a DOI, PMID or file name
    source: str                     # the connector name, e.g. "zenodo"
    title: Optional[str] = None
    url: Optional[str] = None       # landing page or download URL
    text: Optional[str] = None      # full text for the profiler, if the source provides it
    metadata: dict[str, Any] = field(default_factory=dict)  # the source's own metadata, unchanged


@runtime_checkable
class Connector(Protocol):
    name: str

    def search(self, query: str, limit: int = 10) -> Iterable[SourceRecord]:
        """Records that match a free-text query, at most limit. Text may be left out (fetch gets it)."""
        ...

    def fetch(self, identifier: str) -> SourceRecord:
        """One record with its text. Raises KeyError if the identifier is unknown."""
        ...
