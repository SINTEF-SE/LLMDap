"""Tests for the LLM provider layer (llmdap/core/llm/): interface, fake and openai_compatible.

No network: the OpenAI client is replaced by a stub.
"""
import inspect
import json
from types import SimpleNamespace
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

from llmdap.core import config
from llmdap.core.config import Settings
from llmdap.core.llm import LLMProvider, StructuredOutputError, get_provider, schema_prompt, validate_with_retries
from llmdap.core.llm.fake import FakeProvider
from llmdap.core.llm.openai_compatible import OpenAICompatibleProvider


class Form(BaseModel):
    organism: Literal["human", "mouse"] = Field(description="Species the samples come from.")
    sample_count: int
    tissue: Optional[str] = None
    keywords: list[str] = []


MESSAGES = [{"role": "user", "content": "Paper text ..."}]


# --- interface and helpers

def test_providers_follow_the_interface():
    assert isinstance(FakeProvider(), LLMProvider)
    assert isinstance(OpenAICompatibleProvider(model="m", client=object()), LLMProvider)


def test_schema_prompt_has_descriptions_and_allowed_values():
    text = schema_prompt(Form)
    assert "- organism: Species the samples come from. Allowed values: human; mouse." in text
    assert "- sample_count" in text


def test_validate_with_retries_sends_the_error_back():
    answers = iter(["not json", '```json\n{"organism": "cat", "sample_count": 1}\n```',
                    '{"organism": "mouse", "sample_count": 3}'])
    seen = []

    def ask(messages):
        seen.append(messages)
        return next(answers)

    form = validate_with_retries(ask, MESSAGES, Form, max_retries=2)
    assert form.organism == "mouse" and form.sample_count == 3
    assert len(seen) == 3 and "not valid for the schema" in seen[2][-1]["content"]

    with pytest.raises(StructuredOutputError):
        validate_with_retries(lambda m: "{}", MESSAGES, Form, max_retries=1)


# --- fake provider

def test_fake_gives_valid_placeholders_and_given_answers():
    p = FakeProvider(answers={"sample_count": 12})
    form = p.complete_structured(MESSAGES, Form)
    assert form == Form(organism="human", sample_count=12, tissue="fake", keywords=[])
    assert p.calls == [MESSAGES]


def _biomed_schemas():
    from llmdap.core.schemas import biomed

    found = {}
    for _, module in inspect.getmembers(biomed, inspect.ismodule):
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseModel) and obj is not BaseModel and obj.__module__ == module.__name__:
                found[f"{module.__name__}.{name}"] = obj
    return found


def test_fake_fills_every_biomed_schema():
    schemas = _biomed_schemas()
    assert schemas
    for name, schema in schemas.items():
        form = FakeProvider().complete_structured(MESSAGES, schema)
        assert isinstance(form, schema), name


# --- openai_compatible provider with a stub client

class StubCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        parsed, content = reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=content, refusal=None))])


def stub_client(replies):
    completions = StubCompletions(replies)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def test_ollama_request_has_schema_prompt_thinking_off_and_context_length():
    client, calls = stub_client([(Form(organism="mouse", sample_count=2), None)])
    p = OpenAICompatibleProvider(model="qwen3.5:4b", base_url="http://localhost:11434/v1",
                                 reasoning_effort="none", num_ctx=8192, client=client)
    form = p.complete_structured(MESSAGES, Form)
    assert form.organism == "mouse"
    req = calls.requests[0]
    assert req["model"] == "qwen3.5:4b" and req["response_format"] is Form and req["temperature"] == 0.0
    assert req["reasoning_effort"] == "none"
    assert req["extra_body"] == {"options": {"num_ctx": 8192}}
    assert req["messages"][0]["role"] == "system" and "Allowed values: human; mouse." in req["messages"][0]["content"]
    assert req["messages"][1:] == MESSAGES


def test_openai_endpoint_gets_no_extra_prompt_or_options():
    client, calls = stub_client([(Form(organism="human", sample_count=1), None)])
    OpenAICompatibleProvider(model="gpt-4o-mini", client=client).complete_structured(MESSAGES, Form)
    req = calls.requests[0]
    assert req["messages"] == MESSAGES
    assert "reasoning_effort" not in req and "extra_body" not in req


def test_invalid_answer_is_retried_then_fails():
    good = (None, json.dumps({"organism": "human", "sample_count": 4}))
    client, calls = stub_client([(None, '{"organism": "cat"}'), good])
    form = OpenAICompatibleProvider(model="m", client=client).complete_structured(MESSAGES, Form)
    assert form.sample_count == 4
    assert "not valid for the schema" in calls.requests[1]["messages"][-1]["content"]

    client, _ = stub_client([(None, "nonsense")] * 3)
    with pytest.raises(StructuredOutputError, match="after 3 attempts"):
        OpenAICompatibleProvider(model="m", client=client, max_retries=2).complete_structured(MESSAGES, Form)


# --- get_provider from settings

@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    import os
    for name in list(os.environ):
        if name.startswith("LLMDAP_") or name == "OPENAI_API_KEY":
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


def test_get_provider_from_settings(clean_env):
    s = Settings(llm_provider="openai_compatible", llm_base_url="http://localhost:11434/v1",
                 llm_model="qwen3.5:4b", llm_api_key="ollama", llm_reasoning_effort="none", llm_num_ctx=8192)
    p = get_provider(settings=s)
    assert isinstance(p, OpenAICompatibleProvider)
    assert (p.model, p.reasoning_effort, p.num_ctx, p.schema_in_prompt) == ("qwen3.5:4b", "none", 8192, True)
    assert isinstance(get_provider("fake", settings=s), FakeProvider)


def test_get_provider_needs_a_name(clean_env):
    with pytest.raises(ValueError, match="LLMDAP_LLM_PROVIDER"):
        get_provider(settings=Settings())
    with pytest.raises(KeyError, match="available: fake, openai_compatible"):
        get_provider("nope", settings=Settings())
