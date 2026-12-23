"""Provider for OpenAI-compatible chat endpoints: OpenAI, Ollama, vLLM (and later coResearcher).

They differ only in the settings (LLMDAP_LLM_BASE_URL, LLMDAP_LLM_MODEL, LLMDAP_LLM_API_KEY).
Structured output uses the Pydantic schema as response_format, as OpenAIFormFiller in v1.0.1.
Findings from the Ollama test (17 Dec 2026) are built in:
1. backends other than OpenAI constrain the output but do not show the schema to the model,
   so the field descriptions and allowed values are added to the prompt (schema_in_prompt);
2. thinking is switched off with reasoning_effort='none' (setting LLMDAP_LLM_REASONING_EFFORT);
3. the context length is sent as options.num_ctx (setting LLMDAP_LLM_NUM_CTX). Ollama versions
   that ignore it on the OpenAI endpoint need OLLAMA_CONTEXT_LENGTH on the Ollama server instead.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ValidationError

from llmdap.core.llm.base import M, StructuredOutputError, parse_json_answer, schema_prompt
from llmdap.core.registry import llm_providers


def is_openai_endpoint(base_url: Optional[str]) -> bool:
    return not base_url or "api.openai.com" in base_url


@llm_providers.register("openai_compatible")
class OpenAICompatibleProvider:
    name = "openai_compatible"
    supports_constrained = True

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 reasoning_effort: Optional[str] = None, num_ctx: Optional[int] = None,
                 schema_in_prompt: Optional[bool] = None, temperature: Optional[float] = 0.0,
                 max_retries: int = 2, client=None):
        if not model:
            raise ValueError("openai_compatible needs a model (setting LLMDAP_LLM_MODEL)")
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=base_url, api_key=api_key or "unused")
        self.client = client
        self.model = model
        self.base_url = base_url
        self.reasoning_effort = reasoning_effort
        self.num_ctx = num_ctx
        self.schema_in_prompt = (not is_openai_endpoint(base_url)) if schema_in_prompt is None else schema_in_prompt
        self.temperature = temperature
        self.max_retries = max_retries

    @classmethod
    def from_settings(cls, settings) -> "OpenAICompatibleProvider":
        key = settings.llm_api_key or (settings.openai_api_key if is_openai_endpoint(settings.llm_base_url) else None)
        return cls(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=key.get_secret_value() if key else None,
            reasoning_effort=settings.llm_reasoning_effort,
            num_ctx=settings.llm_num_ctx,
        )

    def _request(self, messages: list[dict], schema: type[BaseModel]) -> dict:
        kwargs = dict(model=self.model, messages=messages, response_format=schema)
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.num_ctx:
            kwargs["extra_body"] = {"options": {"num_ctx": self.num_ctx}}
        return kwargs

    def complete_structured(self, messages: list[dict], schema: type[M]) -> M:
        messages = list(messages)
        if self.schema_in_prompt:
            messages = [{"role": "system", "content": schema_prompt(schema)}] + messages
        completions = self.client.chat.completions
        parse = getattr(completions, "parse", None) or self.client.beta.chat.completions.parse
        last_error = None
        for _ in range(self.max_retries + 1):
            try:
                response = parse(**self._request(messages, schema))
            except ValidationError as e:  # the SDK validates the answer itself
                last_error, content = e, None
            else:
                message = response.choices[0].message
                if getattr(message, "parsed", None) is not None:
                    return message.parsed
                content = message.content
                if getattr(message, "refusal", None):
                    raise StructuredOutputError(f"the model refused: {message.refusal}")
                try:
                    return parse_json_answer(content, schema)
                except (ValidationError, ValueError) as e:
                    last_error = e
            messages += [
                {"role": "assistant", "content": content or ""},
                {"role": "user", "content": "The answer is not valid for the schema:\n" + str(last_error)
                 + "\nAnswer again, only with a corrected JSON object."},
            ]
        raise StructuredOutputError(f"no valid {schema.__name__} from {self.model} after "
                                    f"{self.max_retries + 1} attempts: {last_error}")
