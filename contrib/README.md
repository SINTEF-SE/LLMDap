# contrib/: prototypes and student projects

Code here is not part of the `llmdap` package or its releases. Each folder is a small,
separately installable Python package that adds an extension to LLMDap through a
**registry** (see `llmdap/core/registry.py`), so it never edits `llmdap/core/`. Maintainers
promote a contrib package into the main package when it is stable and reviewed.

Extension points (entry-point groups):

| Group | Interface | Example |
|---|---|---|
| `llmdap.connectors` | `llmdap.connectors.base.Connector` (`search`, `fetch` → `SourceRecord`) | `llmdap/connectors/local_files.py` |
| `llmdap.llm_providers` | `llmdap.core.llm.base.LLMProvider` (`complete_structured`) | `llmdap/core/llm/openai_compatible.py`, `fake.py` |
| `llmdap.schemas`, `llmdap.context_shorteners`, `llmdap.form_fillers` | defined in the next refactor steps | – |

## Start a new contrib package

1. Copy `example_plugin/` to `contrib/<your_name>/` and rename the Python package inside.
2. In its `pyproject.toml`, set the name and the entry point:
   ```toml
   [project.entry-points."llmdap.connectors"]
   my_source = "my_package.connector:MySourceConnector"
   ```
3. Install both in the same environment and check that LLMDap finds it:
   ```bash
   pip install -e .                       # LLMDap itself, from the repository root
   pip install -e contrib/<your_name>
   llmdap plugins                         # my_source  [entry point my_package.connector:MySourceConnector]
   pytest contrib/<your_name>
   ```
4. Use it from Python:
   ```python
   from llmdap.core.registry import connectors
   source = connectors.create("my_source", some_option=...)
   for record in source.search("ocean temperature", limit=5): ...
   ```

Rules: tests with no network and no secrets (mock the API, or use a few small open sample
files under `tests/`); API keys only from environment variables or `.env`; no data files
larger than about 1 MB. Interface changes that a contrib package needs are discussed in an
issue first (see `docs/decisions/`).
