"""Tests for the settings (llmdap/core/config.py) and the llmdap command line (step 3)."""
import json

import pydantic
import pytest

from llmdap.core import config
from llmdap.core.config import Settings


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch, tmp_path):
    """No LLMDAP_ or OpenAI variables and no .env from the developer's machine."""
    import os

    for name in list(os.environ):
        if name.startswith("LLMDAP_") or name == "OPENAI_API_KEY":
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


def test_defaults_keep_v101_behaviour():
    s = Settings()
    assert str(s.data_dir) == "/mnt/data/upcast/data"
    assert config.data_folder(s) == "/mnt/data/upcast/data/"
    assert str(s.results_dir) == "all_results"
    assert s.device == "auto"
    assert s.openai_api_key is None


def test_environment_and_dotenv(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("LLMDAP_DATA_DIR=/from/dotenv\nLLMDAP_DEVICE=cpu\n")
    monkeypatch.setenv("LLMDAP_DEVICE", "cuda:3")  # the environment wins over .env
    s = Settings()
    assert config.data_folder(s) == "/from/dotenv/"
    assert s.device == "cuda:3"


def test_data_folder_adds_one_slash():
    assert config.data_folder(Settings(data_dir="/data/")) == "/data/"


@pytest.mark.parametrize("name", ["OPENAI_API_KEY", "LLMDAP_OPENAI_API_KEY"])
def test_openai_key_from_environment(monkeypatch, name):
    monkeypatch.setenv(name, "sk-test")
    s = Settings()
    assert config.require_openai_api_key(s) == "sk-test"
    assert "sk-test" not in repr(s)
    assert "sk-test" not in config.describe_settings(s)


def test_missing_openai_key_gives_clear_error():
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        config.require_openai_api_key(Settings())


@pytest.mark.parametrize(
    "gpus, llm, embed",
    [
        (0, "cpu", "cpu"),          # v1.0.1 failed here
        (1, "cuda:0", "cuda:0"),    # as v1.0.1 (the baseline runs)
        (2, "cuda:1", "cuda:1"),    # v1.0.1 failed on cuda:2
        (4, "cuda:2", "cuda:1"),    # as v1.0.1
    ],
)
def test_auto_device(monkeypatch, gpus, llm, embed):
    import torch

    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    s = Settings()
    assert config.resolve_device("llm", s) == llm
    assert config.resolve_device("embed", s) == embed


def test_explicit_devices():
    s = Settings(device="cpu", llm_device="cuda:0")
    assert config.resolve_device("llm", s) == "cuda:0"
    assert config.resolve_device("embed", s) == "cpu"
    with pytest.raises(ValueError):
        config.resolve_device("other", s)


RUN = ["--dataset", "arxpr3", "--mode", "test", "--no-load", "--save", "--fields_length", "20",
       "--ff_model", "best_choice"]


def test_llmdap_profile_has_same_arguments_as_llmdap_profile_command():
    """The argstring (cache key) must not change with the new command (no 'command' attribute)."""
    from llmdap import cli

    old = vars(cli.parse_terminal_arguments(RUN))
    command, new = cli.parse_app_arguments(["profile"] + RUN)
    assert command == "profile"
    assert vars(new) == old


def test_settings_command(capsys, monkeypatch):
    from llmdap import cli

    monkeypatch.setenv("LLMDAP_DEVICE", "cpu")
    cli.app_main(["settings"])
    out = capsys.readouterr().out
    assert "device = cpu" in out
    assert "llm device (resolved) = cpu" in out


def test_results_are_written_to_results_dir_with_lock(monkeypatch, tmp_path):
    from llmdap.core import run_modules

    monkeypatch.setenv("LLMDAP_RESULTS_DIR", str(tmp_path / "res"))
    config.get_settings.cache_clear()

    class Form(pydantic.BaseModel):
        organism: str

    run_modules.save_form("123", "args-a", {"organism": "human"})
    run_modules.save_form("123", "args-b", "skipped")
    data = json.loads((tmp_path / "res" / "123.json").read_text())
    assert data == {"args-a": {"organism": "human"}, "args-b": "skipped"}
    assert run_modules.load_form("123", "args-a", Form).organism == "human"
    assert run_modules.load_form("123", "args-b", Form) == "skipped"
    assert run_modules.load_form("123", "args-c", Form) is None

    run_modules.save_score("args-a", {"organism": [1]}, {}, {}, "arxpr3")
    scores = json.loads((tmp_path / "res" / "arxpr3_scores.json").read_text())
    assert scores["scores"] == {"args-a": {"organism": [1]}}


def test_ontology_file_names_use_ontology_dir(monkeypatch, tmp_path):
    from llmdap.core.context import get_ontology_descriptions as onto

    monkeypatch.setenv("LLMDAP_ONTOLOGY_DIR", str(tmp_path))
    config.get_settings.cache_clear()
    assert onto.ontology_file("efo.owl") == str(tmp_path / "efo.owl")
    assert onto.ontology_file("/abs/x.owl") == "/abs/x.owl"
