"""A fake LLM provider for tests: no model, no network, the same answer every time.

Each field gets the value given in `answers`, or else a placeholder that fits its type:
the first allowed value of a Literal or Enum, "fake" for text, 0 for numbers, an empty list.
The messages of each call are kept in `calls`, so tests can check the prompts.
"""
from __future__ import annotations

import enum
import types
import typing
from typing import Any, Optional

from pydantic import BaseModel, ValidationError

from llmdap.core.llm.base import M
from llmdap.core.registry import llm_providers


def fake_value(annotation: Any) -> Any:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Annotated:
        return fake_value(args[0])
    if origin is typing.Literal:
        return args[0]
    if origin in (typing.Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        return fake_value(options[0]) if options else None
    if origin in (list, set, frozenset, tuple):
        return []
    if origin is dict:
        return {}
    if isinstance(annotation, type):
        if issubclass(annotation, BaseModel):
            return {name: fake_value(f.annotation) for name, f in annotation.model_fields.items()}
        if issubclass(annotation, enum.Enum):
            return next(iter(annotation)).value
        if issubclass(annotation, bool):
            return False
        if issubclass(annotation, (int, float)):
            return annotation(0)
        if issubclass(annotation, str):
            return "fake"
    return None


@llm_providers.register("fake")
class FakeProvider:
    name = "fake"
    supports_constrained = True

    def __init__(self, answers: Optional[dict] = None):
        self.answers = dict(answers or {})
        self.calls: list[list[dict]] = []

    @classmethod
    def from_settings(cls, settings) -> "FakeProvider":
        return cls()

    def complete_structured(self, messages: list[dict], schema: type[M]) -> M:
        self.calls.append(list(messages))
        values = {name: self.answers[name] if name in self.answers else fake_value(field.annotation)
                  for name, field in schema.model_fields.items()}
        try:
            return schema.model_validate(values)
        except ValidationError:
            # a placeholder broke a constraint (e.g. a minimum length): return it unvalidated
            return schema.model_construct(**values)
