from llmdap.connectors import Connector
from llmdap.core.registry import connectors
from llmdap_example_plugin.connector import StaticConnector


def test_follows_the_connector_interface():
    assert isinstance(StaticConnector(), Connector)


def test_search_and_fetch():
    c = StaticConnector()
    assert [r.identifier for r in c.search("liver")] == ["ex-2"]
    assert "buoys" in c.fetch("ex-1").text


def test_registered_through_entry_point():
    # needs `pip install -e contrib/example_plugin`
    assert connectors.get("example_static") is StaticConnector
