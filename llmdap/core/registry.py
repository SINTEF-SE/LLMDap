"""Registries: the extension points of LLMDap.

A registry maps a name to a class (or factory). Built-in classes register themselves with a
decorator:

    from llmdap.core.registry import llm_providers

    @llm_providers.register("my_backend")
    class MyProvider: ...

Code outside the llmdap package (contrib/ prototypes, partner packages) registers through a
Python entry point instead, so that core/ is never edited. In the plugin's pyproject.toml:

    [project.entry-points."llmdap.connectors"]
    my_source = "my_package.connector:MySourceConnector"

Entry points are loaded the first time a registry is used. `llmdap plugins` lists what is
registered. See docs/decisions/0001-registries-and-plugin-interfaces.md.
"""
from __future__ import annotations

import importlib
import warnings
from importlib.metadata import entry_points
from typing import Any, Callable, Iterator


class Registry:
    def __init__(self, kind: str, group: str, builtins: tuple[str, ...] = ()):
        """kind: name for messages; group: entry-point group; builtins: modules that register built-in classes."""
        self.kind = kind
        self.group = group
        self.builtins = builtins
        self._items: dict[str, Any] = {}
        self._origin: dict[str, str] = {}
        self._loaded = False

    # --- registering
    def register(self, name: str) -> Callable[[Any], Any]:
        """Decorator: @registry.register("name")."""
        def deco(obj):
            self.add(name, obj, origin=getattr(obj, "__module__", "?"))
            return obj
        return deco

    def add(self, name: str, obj: Any, origin: str = "?") -> None:
        if name in self._items and self._items[name] is not obj:
            raise ValueError(f"{self.kind} '{name}' is already registered (by {self._origin[name]})")
        self._items[name] = obj
        self._origin[name] = origin

    # --- loading
    def load(self) -> None:
        """Import the built-in modules and the entry points of this registry (once)."""
        if self._loaded:
            return
        self._loaded = True
        for module in self.builtins:
            importlib.import_module(module)
        for ep in entry_points(group=self.group):
            if ep.name in self._items:
                warnings.warn(f"{self.kind} plugin '{ep.name}' ({ep.value}) ignored: the name is already registered "
                              f"(by {self._origin[ep.name]})")
                continue
            try:
                self.add(ep.name, ep.load(), origin=f"entry point {ep.value}")
            except Exception as e:  # a broken plugin must not stop LLMDap
                warnings.warn(f"{self.kind} plugin '{ep.name}' ({ep.value}) could not be loaded: {e!r}")

    # --- using
    def get(self, name: str) -> Any:
        self.load()
        if name not in self._items:
            raise KeyError(f"unknown {self.kind} '{name}'; available: {', '.join(self.names()) or '(none)'}")
        return self._items[name]

    def create(self, name: str, **kwargs) -> Any:
        """Instantiate the registered class with keyword arguments."""
        return self.get(name)(**kwargs)

    def names(self) -> list[str]:
        self.load()
        return sorted(self._items)

    def origin(self, name: str) -> str:
        self.load()
        return self._origin[name]

    def __contains__(self, name: str) -> bool:
        self.load()
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __repr__(self) -> str:
        return f"Registry({self.kind!r}, group={self.group!r}, loaded={self._loaded})"


# The registries. The LLM providers and connectors have their interfaces now (step 4a);
# schemas, context shorteners and form fillers are filled in the rest of step 4 and in E3,
# when the if/elif block in load_modules.py is replaced.
llm_providers = Registry("LLM provider", "llmdap.llm_providers",
                         builtins=("llmdap.core.llm.openai_compatible", "llmdap.core.llm.fake"))
connectors = Registry("connector", "llmdap.connectors",
                      builtins=("llmdap.connectors.local_files",))
schemas = Registry("schema", "llmdap.schemas")
context_shorteners = Registry("context shortener", "llmdap.context_shorteners")
form_fillers = Registry("form filler", "llmdap.form_fillers")

ALL = {
    "llm_providers": llm_providers,
    "connectors": connectors,
    "schemas": schemas,
    "context_shorteners": context_shorteners,
    "form_fillers": form_fillers,
}
