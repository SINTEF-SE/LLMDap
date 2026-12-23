"""Tests for the connector interface and the local_files example connector."""
import pytest

from llmdap.connectors import Connector, SourceRecord
from llmdap.connectors.local_files import LocalFilesConnector
from llmdap.core.registry import connectors


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "a.txt").write_text("Ocean temperature measured by buoys.")
    (tmp_path / "b.txt").write_text("RNA sequencing of mouse liver.")
    (tmp_path / "c.csv").write_text("not matched by the pattern")
    return tmp_path


def test_local_files_follows_the_interface(folder):
    c = connectors.create("local_files", folder=folder)
    assert isinstance(c, LocalFilesConnector) and isinstance(c, Connector)


def test_search_and_fetch(folder):
    c = LocalFilesConnector(folder)
    hits = list(c.search("LIVER"))
    assert [r.identifier for r in hits] == ["b.txt"] and hits[0].text is None
    assert list(c.search("", limit=1))[0].identifier == "a.txt"
    record = c.fetch("a.txt")
    assert isinstance(record, SourceRecord)
    assert (record.source, record.title, record.text) == ("local_files", "a", "Ocean temperature measured by buoys.")


def test_fetch_unknown_or_outside_folder(folder):
    c = LocalFilesConnector(folder)
    with pytest.raises(KeyError):
        c.fetch("missing.txt")
    with pytest.raises(KeyError):
        c.fetch("../a.txt")
