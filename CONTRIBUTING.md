# Contributing to LLMDap

LLMDap is developed in this repository (GitHub `SINTEF-SE/LLMDap`) by SINTEF and partners in
the RenAI project, and by bachelor and master student groups. This guide covers the set-up,
the workflow, and how to add your own module without changing the core.

Contents: [1. Overview](#1-overview) · [2. Set-up](#2-set-up) · [3. Workflow](#3-workflow) ·
[4. Adding a connector or LLM provider](#4-adding-a-connector-or-llm-provider) ·
[5. Tests and checks](#5-tests-and-checks) · [6. Rules](#6-rules) · [7. Help](#7-help)

## 1. Overview

- **One repository, one main branch.** All work reaches `main` through pull requests (PRs).
  `main` is protected: CI must pass, and a maintainer merges.
- **Extend, do not edit the core.** New sources (connectors) and LLM backends (providers) are
  plug-ins that register themselves (`llmdap/core/registry.py`). Prototypes live in
  `contrib/`, each as a small package of its own.
- **Student groups work in a fork**, sync with `main` every week, and open **one PR at the
  end of the project**. The maintainer tests it and merges it into `main`, or into `contrib/`
  if it is not yet ready for the main package.
- Layout:

  | Folder | What |
  |---|---|
  | `llmdap/core/` | profiler, settings (`config.py`), registries, LLM provider layer (`llm/`) – owned by SINTEF |
  | `llmdap/connectors/` | connector interface (`base.py`) and connectors |
  | `contrib/` | student and experimental packages (plug-ins), not part of releases |
  | `tests/` | unit tests; small open sample data only |
  | `docs/decisions/` | decision records for shared interfaces |
  | `experiments/` | notebooks and evaluation scripts |

## 2. Set-up

### 2.1 Fork and clone

1. On GitHub, click **Fork** on `SINTEF-SE/LLMDap` (one fork per group is enough; add the
   group members as collaborators of the fork).
2. Clone your fork and add the official repository as `upstream`:
   ```bash
   git clone https://github.com/<your-account>/LLMDap.git
   cd LLMDap
   git remote add upstream https://github.com/SINTEF-SE/LLMDap.git
   git config user.name "Your Name"
   git config user.email "<the email of your GitHub account>"
   ```

### 2.2 Python environment: light install (recommended to start)

Enough for connectors, LLM providers, `contrib/` packages and the unit tests. No GPU, no
torch. Works on Windows, Linux and macOS, with Python 3.10–3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements-test.txt
pip install -e . --no-deps         # LLMDap itself, without the heavy dependencies of the full install
pytest -m "not models"             # all pass or are skipped
llmdap plugins                     # lists the registered providers and connectors
```

### 2.3 Full install (only to run the profiling pipeline)

The profiling pipeline of v1.0.1 (keyword retrieval, Hugging Face models) needs Linux and
Python 3.10; on Windows use WSL 2 with Ubuntu (2.4). Without an NVIDIA GPU:

```bash
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
grep -v auto-gptq requirements.txt > /tmp/requirements-cpu.txt   # auto-gptq needs a CUDA GPU
pip install -r /tmp/requirements-cpu.txt
pip install sentence-transformers "peft==0.13.2" "wandb==0.17.8"
pip install -e . --no-deps
echo "LLMDAP_DEVICE=cpu" >> .env
```

Dependencies are pinned properly in a later step of the refactor; until then, report install
problems as an issue. The evaluation data used for the baseline checks are not in the
repository; the maintainers run those checks.

### 2.4 WSL on Windows (only for the full install)

- `wsl --install -d Ubuntu` in PowerShell. If the first start fails with
  `Wsl/Service/E_UNEXPECTED` and you cannot update WSL (no administrator rights), import
  Ubuntu instead: download `ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz` from
  `cloud-images.ubuntu.com/wsl/releases/24.04/current/`, then
  `wsl --import Ubuntu C:\Users\<you>\WSL\Ubuntu <file> --version 2`, and create your user with
  `wsl -d Ubuntu -u root` → `adduser <name>`, `usermod -aG sudo <name>`,
  `printf '[user]\ndefault=<name>\n' >> /etc/wsl.conf`.
- No network inside Ubuntu behind a VPN: create `C:\Users\<you>\.wslconfig` with
  ```ini
  [wsl2]
  networkingMode=mirrored
  dnsTunneling=true
  autoProxy=true
  ```
  and run `wsl --shutdown`.
- Keep your clone inside the Linux file system (`~/...`), not under `/mnt/c`.

### 2.5 A local LLM with Ollama

1. Install Ollama (ollama.com) and pull a small model and an embedding model:
   `ollama pull qwen3.5:4b` and `ollama pull all-minilm` (`qwen3.5:0.8b` for quick tests).
2. Copy `.env.example` to `.env` in the folder you run from; it is set up for Ollama on the
   same machine. Check with `llmdap settings`. Never commit `.env`.
3. Try the provider:
   ```python
   from typing import Literal
   from pydantic import BaseModel, Field
   from llmdap.core.llm import get_provider

   class Form(BaseModel):
       organism: Literal["human", "mouse", "rat"] = Field(description="Species the samples come from")
       assay: Literal["chip-seq", "rna-seq", "wgs"] = Field(description="Sequencing assay")

   provider = get_provider()      # from the LLMDAP_LLM_* settings in .env
   print(provider.complete_structured(
       [{"role": "user", "content": "Fill in the form: ChIP-seq of HeLa cells."}], Form))
   ```
   On a laptop CPU the first call takes some extra seconds to load the model. From WSL,
   Ollama on Windows is reached at `http://localhost:11434` with mirrored networking (2.4).

## 3. Workflow

### Start of a student project

1. The group, the supervisor and a maintainer fill in a **Student project scope** issue
   (Issues → New issue): goal, where the code goes, interfaces used, what will be merged at
   the end, and the date of the final PR.
2. Create a branch in your fork: `git switch -c feature/<topic>`.

### During the project

- **Sync with `main` every week**, so that the final merge stays small:
  ```bash
  git fetch upstream
  git rebase upstream/main          # or: git merge upstream/main
  pytest -m "not models"
  git push --force-with-lease origin feature/<topic>
  ```
- **Sign off every commit** (`git commit -s`, see 6).
- Optional: open a **draft PR** to `SINTEF-SE/LLMDap:main` early. CI then runs on your work and
  the maintainers can follow it; it is not merged before the end of the project.
- Show progress at the monthly sync. Changes to shared interfaces are discussed in an issue
  first; the maintainers may make the change in `main` so that all groups get it.

### End of the project

1. Open the final PR (or mark the draft PR ready) **at least four weeks before thesis
   submission**. Fill in the PR checklist.
2. The maintainer reviews and tests it (on a laptop, and on the GPU server when it changes the
   profiling or LLM path) and merges it into `main`, or into `contrib/`.
3. Tag the state of your fork at submission, e.g. `thesis-2027-<group>`, and cite it in the
   thesis. Code that is not merged stays available in your fork.

### RenAI developers (write access)

Feature branches in this repository (`feature/<topic>`), developed and tested on a laptop,
tested on the GPU server when the profiling or LLM path changes, then merged through a PR.

## 4. Adding a connector or LLM provider

The interfaces are Python Protocols: your class only needs the right attributes and methods.

- **Connector** (`llmdap/connectors/base.py`): `name`, `search(query, limit)` and
  `fetch(identifier)`, returning `SourceRecord` objects (identifier, source, title, url, text,
  metadata). Example: `llmdap/connectors/local_files.py`.
- **LLM provider** (`llmdap/core/llm/base.py`): `name`, `supports_constrained`, and
  `complete_structured(messages, schema)`, returning an instance of the Pydantic schema.
  Examples: `openai_compatible.py` and `fake.py` (the fake provider gives fixed answers for tests).

Put a new module in its own package under `contrib/` and register it through an entry point;
start from `contrib/example_plugin/` and follow `contrib/README.md`:

```toml
[project.entry-points."llmdap.connectors"]
my_source = "my_package.connector:MySourceConnector"
```

```bash
pip install -e contrib/<your_package>
llmdap plugins                     # shows my_source and where it comes from
```

The design is explained in `docs/decisions/0001-registries-and-plugin-interfaces.md`.

## 5. Tests and checks

| Check | Command | In CI |
|---|---|---|
| Unit tests (light) | `pytest -m "not models"` | Ubuntu (Python 3.10, 3.12) and Windows (3.12) |
| Tests of a contrib package | `pytest contrib/<your_package>` | the example package; add yours to the CI workflow in the final PR |
| Lint | `ruff check .` (checks the files listed in `pyproject.toml`, including all of `contrib/` and `llmdap/connectors/`) | yes |
| Secrets | `gitleaks git .` (optional locally) | yes, whole history |
| Sign-off | `git log` shows `Signed-off-by:` on each commit | yes, on PRs |

Optional: `pip install pre-commit && pre-commit install` runs ruff, gitleaks and a
large-file check before each commit. Tests must not use the network or API keys: mock the
source's API, or use a few small open sample files in your package's `tests/` folder.
CI runs on PRs from forks after a maintainer has approved the first run.

## 6. Rules

- **Licence and sign-off.** The repository is MIT-licensed; contributions are accepted under
  the same licence. Sign off each commit with `git commit -s`; this adds
  `Signed-off-by: Your Name <email>` and confirms the [Developer Certificate of
  Origin](https://developercertificate.org/) (you have the right to submit the code). To sign
  off earlier commits of your branch: `git rebase --signoff upstream/main`.
- **No data, secrets or personal data in git.** API keys go in `.env` or environment variables
  (`.env` is ignored by git). Only small, open sample files (under about 1 MB) in tests. No
  personal data; restricted research-infrastructure data stay with the infrastructure.
- **Shared interfaces** (connector and provider interfaces, registries, the record model, the
  API) change only after an issue, a decision record in `docs/decisions/` and maintainer
  approval. Interface changes are announced at least two weeks before they are merged.
- **Thesis and code.** Your thesis text is yours; the code you contribute follows the MIT
  licence. Agree on anything special with your supervisor in the scope issue.

## 7. Help

- Questions and problems: open an issue (bug report or feature template), or ask at the monthly sync.
- Security problems or a leaked key: contact the maintainers directly instead of opening an issue.
