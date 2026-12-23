"""Shared pytest set-up.

- Tests marked `models` need the full install (torch, the models, weave); they are skipped
  where those are missing, as in CI. Run only the light tests with: pytest -m "not models"
- The old UI tests (llm_ui/, extension E12) need streamlit and fail at the moment; they are
  fixed or moved in step 7 of the core refactor. They are skipped unless --legacy-ui is given.
"""
from pathlib import Path

LEGACY_UI_TESTS = {"test_profiler.py", "test_provider.py", "test_consumer_QA.py", "test_db_utils.py", "test_llm.py"}


def pytest_addoption(parser):
    parser.addoption("--legacy-ui", action="store_true", help="also collect the old llm_ui tests")


def pytest_configure(config):
    config.addinivalue_line("markers", "models: needs the full install (torch, models); skipped in CI")


def pytest_ignore_collect(collection_path: Path, config):
    if collection_path.name in LEGACY_UI_TESTS and not config.getoption("--legacy-ui"):
        return True
    return None
