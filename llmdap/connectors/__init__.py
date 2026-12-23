"""Connectors: one module or plug-in per source. See llmdap/connectors/base.py for the interface."""
from llmdap.connectors.base import Connector, SourceRecord

__all__ = ["Connector", "SourceRecord"]
