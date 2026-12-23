"""The LLM provider interface.

A provider sends chat messages to an LLM and returns an instance of a Pydantic schema
(structured output). Providers differ in how they get valid output:

- supports_constrained = True: the backend restricts the output to the schema
  (OpenAI structured outputs, Ollama's format=<JSON schema>, Outlines);
- False: the answer is parsed and validated with Pydantic, and the request is repeated
  with the error message (validate_with_retries).

Providers are registered in llmdap.core.registry.llm_providers and created from the
settings with llmdap.core.llm.get_provider().
"""
from __future__ import annotations

import json
from typing import Callable, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    supports_constrained: bool

    def complete_structured(self, messages: list[dict], schema: type[M]) -> M:
        """Return an instance of schema, answering the chat messages."""
        ...


class StructuredOutputError(RuntimeError):
    """The LLM did not return a valid instance of the schema (after the retries)."""


def schema_prompt(schema: type[BaseModel]) -> str:
    """The fields of a schema, with descriptions and allowed values, as prompt text.

    Needed for backends that constrain the output but do not show the schema to the
    model (Ollama): without it, the model only sees the field names.
    """
    js = schema.model_json_schema()
    defs = js.get("$defs", {})
    lines = ["Fill in these fields and answer only with a JSON object with these keys:"]
    for name, prop in js.get("properties", {}).items():
        prop = _resolve(prop, defs)
        text = f"- {name}"
        if prop.get("description"):
            text += f": {prop['description']}"
        allowed = _allowed_values(prop, defs)
        if allowed:
            text += " Allowed values: " + "; ".join(str(v) for v in allowed) + "."
        lines.append(text)
    return "\n".join(lines)


def _resolve(prop: dict, defs: dict) -> dict:
    if "$ref" in prop:
        target = defs.get(prop["$ref"].split("/")[-1], {})
        return {**target, **{k: v for k, v in prop.items() if k != "$ref"}}
    return prop


def _allowed_values(prop: dict, defs: dict) -> list:
    prop = _resolve(prop, defs)
    if "enum" in prop:
        return list(prop["enum"])
    if "const" in prop:
        return [prop["const"]]
    for key in ("anyOf", "oneOf"):
        if key in prop:
            values = []
            for option in prop[key]:
                values += _allowed_values(option, defs)
            return values
    if prop.get("type") == "array" and "items" in prop:
        return _allowed_values(prop["items"], defs)
    return []


def parse_json_answer(text: str, schema: type[M]) -> M:
    """Validate an LLM answer as the schema; tolerates ```json fences around the object."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return schema.model_validate_json(text)


def validate_with_retries(ask: Callable[[list[dict]], str], messages: list[dict], schema: type[M],
                          max_retries: int = 2) -> M:
    """Ask, validate the answer against the schema, and ask again with the error message."""
    messages = list(messages)
    last_error = None
    for _ in range(max_retries + 1):
        answer = ask(messages)
        try:
            return parse_json_answer(answer, schema)
        except (ValidationError, json.JSONDecodeError, ValueError) as e:
            last_error = e
            messages += [
                {"role": "assistant", "content": answer or ""},
                {"role": "user", "content": "The answer is not valid for the schema:\n" + str(e)
                 + "\nAnswer again, only with a corrected JSON object."},
            ]
    raise StructuredOutputError(f"no valid {schema.__name__} after {max_retries + 1} attempts: {last_error}")
