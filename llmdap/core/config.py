"""Settings for LLMDap: paths, devices, secrets and the LLM backend.

Settings describe the machine a run happens on. They are read from environment variables
with the prefix LLMDAP_, or from a .env file in the current folder (see .env.example).
The run arguments (arguments.yaml and the command line) are separate: they describe the
experiment, and together they form the cache key of a run. Settings are therefore not
part of the cache key; a setting that changes results must not be changed between runs
that share a results folder.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLMDAP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- paths
    data_dir: Path = Field(
        Path("/mnt/data/upcast/data"),
        description="Folder with the evaluation data: label files and all_xmls/ (the v1.0.1 path is the default)",
    )
    results_dir: Path = Field(
        Path("all_results"),
        description="Folder for the per-paper results and scores (the run cache); relative paths start at the current folder",
    )
    ontology_dir: Path = Field(
        Path("ontologies"),
        description="Folder with the OWL files (obi.owl, bto.owl, efo.owl); relative paths start at the current folder",
    )

    # --- devices
    device: str = Field(
        "auto",
        description="'auto', 'cpu', 'cuda', 'cuda:N' or 'mps'. 'auto' uses the CPU without a GPU, "
        "and the v1.0.1 GPU layout with GPUs (see resolve_device)",
    )
    llm_device: Optional[str] = Field(None, description="Device for a local Hugging Face LLM; overrides device")
    embed_device: Optional[str] = Field(None, description="Device for the embedding model; overrides device")

    # --- secrets
    openai_api_key: Optional[SecretStr] = Field(
        None,
        validation_alias=AliasChoices("LLMDAP_OPENAI_API_KEY", "OPENAI_API_KEY", "openai_api_key"),
        description="OpenAI API key, used by --ff_model 4om and 4o (replaces openai_key.py)",
    )

    # --- LLM backend, used by the LLM providers from step 4 on (read, but not used yet)
    llm_provider: Optional[str] = Field(None, description="openai_compatible, hf_outlines or fake")
    llm_base_url: Optional[str] = Field(None, description="e.g. http://localhost:11434/v1 for Ollama")
    llm_model: Optional[str] = None
    llm_api_key: Optional[SecretStr] = None
    llm_reasoning_effort: Optional[str] = Field(None, description="'none' switches thinking off (Qwen3.5)")
    llm_num_ctx: Optional[int] = Field(None, description="Context length for Ollama")
    embed_model: Optional[str] = Field(None, description="Embedding model of the LLM backend, e.g. all-minilm")


@lru_cache(maxsize=None)
def get_settings() -> Settings:
    """The settings of this process (read once; call get_settings.cache_clear() to re-read)."""
    return Settings()


def data_folder(settings: Optional[Settings] = None) -> str:
    """The data folder as a string ending in '/', as the data loaders expect."""
    s = settings or get_settings()
    return str(s.data_dir).rstrip("/\\") + "/"


def resolve_device(kind: str, settings: Optional[Settings] = None) -> str:
    """Device for kind 'llm' or 'embed'.

    'auto' keeps the v1.0.1 layout where it worked and fixes it where it failed:
    no GPU -> cpu (v1.0.1 failed); one GPU -> cuda:0 (as v1.0.1);
    two GPUs -> embeddings cuda:1, LLM cuda:1 (v1.0.1 failed on cuda:2);
    three or more -> embeddings cuda:1, LLM cuda:2 (as v1.0.1).
    """
    if kind not in ("llm", "embed"):
        raise ValueError(f"kind must be 'llm' or 'embed', not {kind!r}")
    s = settings or get_settings()
    choice = (s.llm_device if kind == "llm" else s.embed_device) or s.device
    if choice != "auto":
        return choice

    try:
        import torch
    except ImportError:  # light install without torch: nothing runs on a GPU
        return "cpu"

    n = torch.cuda.device_count()
    if n == 0:
        return "cpu"
    if n == 1:
        return "cuda:0"
    if kind == "embed":
        return "cuda:1"
    return "cuda:2" if n > 2 else "cuda:1"


def require_openai_api_key(settings: Optional[Settings] = None) -> str:
    s = settings or get_settings()
    if s.openai_api_key is None or not s.openai_api_key.get_secret_value():
        raise RuntimeError(
            "No OpenAI API key. Set OPENAI_API_KEY (or LLMDAP_OPENAI_API_KEY) in the environment "
            "or in a .env file in the current folder. openai_key.py is no longer read."
        )
    return s.openai_api_key.get_secret_value()


def describe_settings(settings: Optional[Settings] = None) -> str:
    """The effective settings as text, with secrets hidden (for `llmdap settings`)."""
    s = settings or get_settings()
    lines = []
    for name in type(s).model_fields:
        value = getattr(s, name)
        if isinstance(value, SecretStr):
            value = "(set)" if value.get_secret_value() else "(empty)"
        lines.append(f"{name} = {value}")
    for kind in ("llm", "embed"):
        lines.append(f"{kind} device (resolved) = {resolve_device(kind, s)}")
    return "\n".join(lines)


NLTK_RESOURCES = {
    # resource name -> path for nltk.data.find
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}


@lru_cache(maxsize=None)
def ensure_nltk_data() -> None:
    """Download the nltk data used when reading papers, once, and only if missing.

    v1.0.1 called nltk.download() on every import of load_modules (which needs the network).
    """
    import nltk

    for resource, path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)
