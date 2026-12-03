# Milestone 2 — Repository and environment setup (Windows CMD)

## What we are building

A working, reproducible Python environment and the project skeleton every later milestone
plugs into: the installable `eip` package, validated configuration, logging, an environment
checker and a first test suite.

## Why it matters

- **Reproducibility.** `requirements.txt` is a lock file: every package, including
  dependencies of dependencies, is pinned. You, a reviewer and the Docker image all get
  identical versions.
- **Imports that just work.** `pip install -e .` registers `src/eip` as a package, so
  `import eip` works from scripts, tests, notebooks, Streamlit and VS Code without
  `sys.path` hacks.
- **Fail fast.** Config typos (an overlapping date split, a bad LLM provider name) are caught
  at startup with a clear message instead of deep inside a training run.

## Files in this milestone

| File | Purpose |
| --- | --- |
| `pyproject.toml` | Package metadata (`eip`), pytest and ruff settings |
| `requirements.in`, `requirements-dev.in` | Direct dependencies you edit |
| `requirements.txt`, `requirements-dev.txt` | Generated lock files (do not hand-edit) |
| `configs/config.yaml` | Paths, CFPB archive files, time splits, 8 GB training cap |
| `configs/logging.yaml` | Log format, console + rotating file handlers |
| `.env.example` | Template for machine settings and secrets (copy to `.env`) |
| `.gitignore`, `.gitattributes` | Keep data, models, secrets out of Git; normalize line endings |
| `.vscode/settings.json`, `extensions.json` | Interpreter, CMD terminal, pytest, ruff |
| `src/eip/config.py` | Loads and validates `config.yaml` and `.env` |
| `src/eip/logging_setup.py` | One log file per process (`logs/<app>.log`) |
| `src/eip/exceptions.py` | Project error types, later mapped to HTTP errors |
| `src/eip/<subpackage>/` | Empty packages, one per later milestone |
| `scripts/check_env.py` | The validation gate for this milestone |
| `tests/` | 43 tests: config, logging, and dependency smoke tests |

## Prerequisites

- Python **3.12** from python.org, installed with the "py launcher" option ticked
- Git for Windows
- VS Code with the extensions it suggests when you open the folder
- About 15 GB free disk space

Open **Command Prompt** (not PowerShell). Every command below is for CMD.

## Steps

### 1. Unzip and enter the project

Unzip into a short path, for example `C:\dev\`. Long paths can break some package installs.

```bat
cd /d C:\dev\enterprise-intelligence-platform
```

`/d` also switches drive if you are on another one.

### 2. Confirm Python 3.12

```bat
py -3.12 --version
```

Expected: `Python 3.12.x`. If you see an error, check the troubleshooting section below.

### 3. Create the virtual environment

```bat
py -3.12 -m venv .venv
```

This creates a private Python in `.venv\`, so project packages never touch your system Python.
It prints nothing when it succeeds.

### 4. Activate it

```bat
.venv\Scripts\activate.bat
```

Expected: your prompt now starts with `(.venv)`. Repeat this step every time you open a new
terminal for this project. VS Code does it automatically once the interpreter is selected (step 10).

### 5. Upgrade pip

```bat
python -m pip install --upgrade pip
```

Expected: `Successfully installed pip-...` or `Requirement already satisfied`.

### 6. Install the pinned dependencies

```bat
pip install -r requirements.txt -r requirements-dev.txt
```

This downloads and installs every locked package. The lock file includes the PyTorch CPU index
line, so you get the small CPU-only torch build, and it also installs the spaCy English model.
The first install takes several minutes, depending on your connection.

Expected last line: `Successfully installed ...` followed by a long package list.

### 7. Install the project package (editable)

```bat
pip install -e . --no-deps
```

`-e` means "editable": code changes in `src\eip` take effect immediately, without reinstalling.
`--no-deps` stops pip from re-resolving versions; the lock file already handled that.

Expected: `Successfully installed eip-0.1.0`.

### 8. Create your `.env`

```bat
copy .env.example .env
```

Expected: `1 file(s) copied.` The defaults (local Ollama, `llama3.2:3b`) need no edits for now.
`.env` is gitignored, so anything you put in it stays on your machine.

### 9. Run the validation gate

```bat
python scripts\check_env.py
echo %ERRORLEVEL%
```

Expected output, shortened. Your paths, RAM, disk and CPU numbers will differ:

```text
PASS  Python 3.12.x (...\.venv\Scripts\python.exe)
PASS  Virtual environment active: ...\.venv
PASS  RAM 7.8 GB, 8 logical CPUs
PASS  Free disk on project drive: 120.4 GB (recommend >= 15)
PASS  configs/config.yaml valid (8 archive files, train 2025-09-01 to 2026-02-28)
PASS  raw_dir: ...\data\raw            (one line per folder)
PASS  .env found
PASS  Settings valid: LLM_PROVIDER=ollama, LLM_MODEL=llama3.2:3b
PASS  numpy==2.5.5                     (one line per library)
PASS  torch==2.15.0+cpu
PASS  torch CPU tensor math works (... threads, CUDA available: False)
PASS  spaCy model en_core_web_sm loads; sample entities: [('250', 'MONEY'), ('Example Bank', 'ORG')]
WARN  Ollama not reachable at http://localhost:11434 (needed from Milestone 8): ConnectError
Summary: 0 failure(s), 1 warning(s)
Environment ready for Milestone 3.
0
```

The last `0` is the exit code: `0` means pass, `1` means at least one FAIL line.
The Ollama warning is expected until Milestone 8. A RAM warning on an 8 GB machine is fine.
The same output is saved to `logs\check_env.log`.

### 10. Run the tests

```bat
pytest -m "not smoke"
pytest
```

The first command runs the fast unit tests (config, logging). The second also runs the smoke
tests that import torch, MLflow and ChromaDB.

Expected:

```text
20 passed, 23 deselected in 0.xxs
43 passed in x.xxs
```

### 11. Open in VS Code

```bat
code .
```

When VS Code asks, install the recommended extensions. Then press `Ctrl+Shift+P`, choose
**Python: Select Interpreter**, and pick `.venv\Scripts\python.exe`. The Testing panel
(flask icon) should list the 43 tests.

### 12. First commit

```bat
git init
git add .
git status
git commit -m "Milestone 2: repository scaffold and environment"
```

Check the `git status` output before committing: `.env`, `.venv\`, `data\` contents and
`logs\*.log` must **not** be listed. If Git asks who you are, run these once and commit again:

```bat
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## Validation checklist

- [ ] `check_env.py` prints `0 failure(s)` and exit code `0`
- [ ] `pytest` prints `43 passed`
- [ ] VS Code uses `.venv` and shows the tests
- [ ] First commit made, without `.env`

Send me the `check_env.py` summary and the `pytest` line (or any FAIL lines). Milestone 3
starts once these pass on your machine.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `'py' is not recognized` | Python launcher not installed | Re-run the Python 3.12 installer and tick "py launcher", or call Python by its full path, e.g. `%LOCALAPPDATA%\Programs\Python\Python312\python.exe -m venv .venv` |
| `No suitable Python runtime found` | Python 3.12 not installed | `py -0` lists installed versions; install 3.12 |
| No `(.venv)` after activating | You are in PowerShell | Use Command Prompt; in VS Code the default terminal is set to CMD |
| `No matching distribution found for torch==2.15.0+cpu` | pip could not reach the PyTorch index | Install with `-r requirements.txt` (it carries the index line), not `pip install torch`; on an office network, check whether `download.pytorch.org` is blocked |
| `OSError: [WinError 126]` or `c10.dll` error when importing torch | Microsoft Visual C++ runtime missing | Install the x64 Visual C++ Redistributable from `https://aka.ms/vs/17/release/vc_redist.x64.exe`, then reopen CMD |
| `en_core_web_sm` fails to download | GitHub blocked or offline | Download the `.whl` from the URL in `requirements.txt` in a browser, then `pip install <path-to-whl>` |
| Errors mentioning very long file paths | Windows 260-character path limit | Keep the project near the drive root (`C:\dev\...`), or enable long paths in an **admin** CMD: `reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f` and reboot |
| `FAIL Python 3.x found; this project is pinned to 3.12` | Venv was made with another Python | `deactivate`, then `rmdir /s /q .venv` and repeat steps 3–7 |
| `Invalid environment settings (.env)` | A typo in `.env`, e.g. `LLM_PROVIDER=olama` | Fix the value; allowed providers are `ollama`, `openai_compatible`, `none` |
| `'pytest' is not recognized` | Venv not active | Run step 4, or use `python -m pytest` |
| First import of torch or MLflow takes a long time | Antivirus scanning new files | Normal on the first run only |
