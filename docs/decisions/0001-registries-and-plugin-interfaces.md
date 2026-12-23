# 0001: Registries and plug-in interfaces

Status: proposed (core refactor E1, step 4a), December 2026

## Context

In v1.0.1, every new LLM, schema, context shortener or form filler means another branch in
the if/elif block of `load_modules.py`. Several student and partner groups will add
connectors, LLM backends and schemas in parallel; editing the same file would make them
collide. Their prototypes live in `contrib/` or in their own packages, not in `llmdap/core/`.

## Decision

1. **One registry per kind of extension** (`llmdap/core/registry.py`): `llm_providers`,
   `connectors`, `schemas`, `context_shorteners`, `form_fillers`. A registry maps a name to a
   class. Built-in classes register with a decorator (`@llm_providers.register("fake")`).
2. **Code outside the package registers through entry points**, one group per registry
   (`llmdap.connectors`, `llmdap.llm_providers`, ...). Entry points are loaded the first time
   a registry is used. A plug-in that fails to load gives a warning, not an error; a name
   that is already registered is not overridden.
3. **Interfaces are Python Protocols** (structural typing): a plug-in does not import or
   subclass a base class to be valid, and tests check it with `isinstance(obj, Protocol)`.
   - `LLMProvider.complete_structured(messages, schema) -> schema instance`, with
     `supports_constrained` telling whether the backend restricts the output to the schema.
     Without it, the answer is validated with Pydantic and the request repeated with the error.
   - `Connector.search(query, limit) -> SourceRecord...` and `Connector.fetch(identifier) -> SourceRecord`.
4. **In E1 only these two interfaces are defined.** E1 implements the `openai_compatible`
   provider (OpenAI, Ollama, vLLM, later coResearcher; they differ only in settings) and a
   `fake` provider for tests; `local_files` is the example connector. The other registries
   are filled when the if/elif block is replaced (rest of step 4) and in E3 (schemas).
5. **`SourceRecord` is kept small** (identifier, source, title, url, text, metadata). The
   CDIF-based record model (E3) builds on it.

## Consequences

- A new connector or LLM backend needs no change in `llmdap/core/`.
- The interfaces are shared contracts: changing them needs an issue, a decision record and
  maintainer approval, announced at the monthly sync at least two weeks before the merge.
- `llmdap plugins` shows what is registered and where it comes from.
- The run arguments (`--ff_model`, `--context_shortener`, ...) keep their names; in step 4
  they become registry names, so the cache keys of earlier runs stay valid.
