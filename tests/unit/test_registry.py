"""Tests for the registries (llmdap/core/registry.py) and `llmdap plugins`."""
import warnings
from importlib.metadata import EntryPoint

import pytest

from llmdap.core import registry as reg
from llmdap.core.registry import Registry


def test_register_get_create():
    r = Registry("thing", "llmdap.test_things")

    @r.register("a")
    class A:
        def __init__(self, x=1):
            self.x = x

    assert r.get("a") is A
    assert r.create("a", x=5).x == 5
    assert r.names() == ["a"] and "a" in r


def test_unknown_name_lists_available():
    r = Registry("thing", "llmdap.test_things")
    r.add("a", object)
    with pytest.raises(KeyError, match="unknown thing 'b'; available: a"):
        r.get("b")


def test_duplicate_name_is_an_error():
    r = Registry("thing", "llmdap.test_things")
    r.add("a", int)
    with pytest.raises(ValueError, match="already registered"):
        r.add("a", str)


def _fake_entry_points(eps):
    def entry_points(group):
        return [ep for ep in eps if ep.group == group]
    return entry_points


def test_entry_points_are_loaded(monkeypatch):
    eps = [EntryPoint("frac", "fractions:Fraction", "llmdap.test_things")]
    monkeypatch.setattr(reg, "entry_points", _fake_entry_points(eps))
    r = Registry("thing", "llmdap.test_things")
    from fractions import Fraction
    assert r.get("frac") is Fraction
    assert "entry point" in r.origin("frac")


def test_broken_or_duplicate_plugin_gives_warning_not_error(monkeypatch):
    eps = [EntryPoint("broken", "no_such_module_xyz:Thing", "llmdap.test_things"),
           EntryPoint("a", "fractions:Fraction", "llmdap.test_things")]
    monkeypatch.setattr(reg, "entry_points", _fake_entry_points(eps))
    r = Registry("thing", "llmdap.test_things")
    r.add("a", int)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert r.names() == ["a"]
    messages = " ".join(str(x.message) for x in w)
    assert "could not be loaded" in messages and "already registered" in messages
    assert r.get("a") is int


def test_builtins_are_registered():
    assert {"openai_compatible", "fake"} <= set(reg.llm_providers.names())
    assert "local_files" in reg.connectors.names()


def test_plugins_command(capsys):
    from llmdap import cli

    cli.app_main(["plugins"])
    out = capsys.readouterr().out
    assert "llm_providers (entry-point group llmdap.llm_providers):" in out
    assert "  fake  [llmdap.core.llm.fake]" in out
    assert "local_files" in out
