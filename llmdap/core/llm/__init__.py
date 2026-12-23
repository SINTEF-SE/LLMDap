"""LLM provider layer: the LLMProvider interface, the providers and get_provider()."""
from __future__ import annotations

from typing import Optional

from llmdap.core.llm.base import LLMProvider, StructuredOutputError, schema_prompt, validate_with_retries
from llmdap.core.registry import llm_providers

__all__ = ["LLMProvider", "StructuredOutputError", "get_provider", "schema_prompt", "validate_with_retries"]


def get_provider(name: Optional[str] = None, settings=None) -> LLMProvider:
    """Create the LLM provider named in the settings (LLMDAP_LLM_PROVIDER), or the given one."""
    from llmdap.core.config import get_settings

    s = settings or get_settings()
    name = name or s.llm_provider
    if not name:
        raise ValueError("no LLM provider: set LLMDAP_LLM_PROVIDER (available: "
                         + ", ".join(llm_providers.names()) + ")")
    cls = llm_providers.get(name)
    return cls.from_settings(s) if hasattr(cls, "from_settings") else cls()
