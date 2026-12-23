## What this PR does

<!-- One or two sentences. Link the issue: "Closes #123" or "Part of #123". -->

## Checklist

- [ ] Linked to an issue (for student projects: the scope issue of the group)
- [ ] Tests added or updated; `pytest -m "not models"` passes locally
- [ ] Every commit is signed off (`git commit -s`)
- [ ] No data files, results, API keys or `.env` in the commits; no private paths or server names
- [ ] Documentation updated (docstrings, README or `docs/`) where behaviour changes
- [ ] Shared interfaces (`llmdap/core/llm/base.py`, `llmdap/connectors/base.py`, record model, API) are unchanged, or the change was agreed in an issue and has a note in `docs/decisions/`

## Checks for changes to the profiling or LLM path (maintainers fill in)

<!-- Not needed for connectors, contrib/ packages, docs or tests only. -->

- [ ] L1: B0 N=20 on a laptop, same results as the baseline
- [ ] L2: smoke test with a small local model (Ollama)
- [ ] L3: B1 N=20 on the GPU server, same results as the baseline
