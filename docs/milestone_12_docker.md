# Milestone 12 — Docker, continuous integration and publishing on GitHub (Windows CMD)

## What we are building

- **A Docker image** that runs the API, the web interface and the batch jobs the same way
  on any machine.
- **Docker Compose** to start the API and UI together, using the models, data and document
  index already in your project folder.
- **GitHub Actions CI**: every push runs the linter, the test suite and a Docker build.
- **Publishing the repository** on GitHub without data, models or secrets.

## How it was tested

On the Linux test machine (Docker 29.9, 2 cores, 7.8 GB):

| Check | Result |
| --- | --- |
| Image build | 4 min 40 s; image 3.68 GB (CPU-only PyTorch; no data inside); runs as an unprivileged user |
| `docker compose up` | both containers healthy in under a minute; `/ready` green for all four components |
| Endpoints from the host | risk, route, ask (cited FDCPA answer through Ollama on the host) all correct |
| Batch job in a container | `docker compose run --rm api python scripts/monitor.py` wrote the report and an MLflow run |
| UI in a container | triage page scored the example complaint through the API container |
| Memory | API container 387 MB with the ML models loaded; UI container 167 MB |
| CI workflow | YAML validated; the Docker smoke test it runs passed on the image. **Not yet run on GitHub** (that happens on your first push) |

Docker Desktop on Windows was not available on the test machine, so the Windows-specific
points below (Docker Desktop memory, `host.docker.internal` reaching the Ollama app) follow
Docker's documented behaviour; troubleshooting covers what to do if one differs.

Testing found three real problems, now fixed:

1. **LightGBM failed to load in the container** (`libgomp.so.1: cannot open shared object
   file`): the slim Linux image lacks the OpenMP runtime that Windows gets inside
   LightGBM's own package. The image installs `libgomp1`.
2. **MLflow could not write from the container** (`Permission denied`): MLflow stores the
   absolute artifact path of each experiment, and a store created on Windows
   (`C:\p1\...`) or on the host cannot be written from Linux containers. Runs started in
   Docker use their own store, `artifacts\mlflow-docker.db`; your Windows runs are
   untouched.
3. **Debian packages over plain HTTP were blocked by the test network's proxy.** The image
   now fetches them over HTTPS, and a TLS-inspecting proxy's certificate can be passed at
   build time (`--secret id=ca,src=...`), which corporate networks often need.

## Files added

| File | Purpose |
| --- | --- |
| `Dockerfile` | One image: Python 3.12 slim, pinned dependencies, the `eip` package, non-root user |
| `.dockerignore` | Keeps `.env`, data, models, logs and the venv out of the image |
| `docker-compose.yml` | `api` and `ui` services, health checks, mounted folders; optional `ollama` profile |
| `.github/workflows/ci.yml` | Lint + tests + Docker build on every push and pull request |
| `docs/architecture.md`, `docs/images/*.png` | Architecture diagrams |
| `docs/portfolio.md` | Resume bullets, interview talking points, limitations |

## Part A — Run it in Docker

### 1. Install Docker Desktop

Download Docker Desktop for Windows from https://www.docker.com/products/docker-desktop/
and install it with the WSL 2 option (the default). Restart when asked, start Docker
Desktop, and wait until it says *Engine running*. Check in Command Prompt:

```bat
docker version
```

Both a `Client` and a `Server` section should print.

**Memory on 8 GB:** Docker Desktop gives its Linux VM about half of your RAM by default.
That is enough for the API and UI (about 0.6 GB together), which is why the LLM stays in
the Ollama app on Windows rather than in Docker.

### 2. Make sure the data, models and index exist

The containers use your project folder's `data\`, `artifacts\`, `reports\` and `logs\`. If you
followed Milestones 3–8 they are ready. Ollama must be running with `qwen3.5:2b` pulled.

### 3. Build and start

```bat
cd C:\p1\enterprise-intelligence-platform
```

```bat
docker compose up -d --build
```

The first build downloads about 1.5 GB and takes 5–20 minutes depending on your
connection; later starts take seconds. Check:

```bat
docker compose ps
```

Expected: `api` and `ui` both `Up ... (healthy)`. Then open http://localhost:8501 (UI) and
http://127.0.0.1:8000/docs (API). The first search downloads the embedding models (about
250 MB) into a Docker volume, once.

Stop the local `run_api.py` / `run_app.bat` first if they are running: they use the same
ports.

### 4. Everyday commands

| Task | Command |
| --- | --- |
| See logs | `docker compose logs -f api` (Ctrl+C to stop watching) |
| Readiness | `curl http://127.0.0.1:8000/ready` |
| Run the monitor in a container | `docker compose run --rm api python scripts/monitor.py` |
| Index new documents | `docker compose run --rm api python scripts/ingest_documents.py` |
| Stop | `docker compose down` |
| Rebuild after code changes | `docker compose up -d --build` |

### 5. Optional: Ollama in Docker too (16 GB RAM or more)

```bat
set EIP_DOCKER_LLM_URL=http://ollama:11434
```

```bat
docker compose --profile ollama up -d --build
```

```bat
docker compose exec ollama ollama pull qwen3.5:2b
```

The `ollama` container already has the prompt cache switched off (`LLAMA_ARG_CACHE_RAM=0`).

## Part B — Publish on GitHub

### 1. Check that nothing private would be uploaded

```bat
git status
```

If it says `not a git repository`, run `git init` first. Then:

```bat
git check-ignore .env data/processed/train.parquet artifacts/mlflow.db
```

All three paths must be printed back: that means Git ignores them. Your `.env`, the
dataset (CFPB data is public, but large), trained models, the MLflow store and logs stay on
your computer. (The empty folders themselves are kept through small `.gitkeep` files, so a
fresh clone has the right structure.)

### 2. Commit

```bat
git add .
```

```bat
git status
```

Read the list: no `.env`, and nothing under `data/`, `artifacts/` or `logs/` except
`.gitkeep` files. About 210 files in total. Then:

```bat
git commit -m "Enterprise Intelligence Platform: milestones 1-12"
```

### 3. Create the repository and push

On https://github.com/new create a repository named `enterprise-intelligence-platform`,
**without** a README, .gitignore or license (the project has them). Then, replacing
`YOUR-USERNAME`:

```bat
git branch -M main
```

```bat
git remote add origin https://github.com/YOUR-USERNAME/enterprise-intelligence-platform.git
```

```bat
git push -u origin main
```

Git asks you to sign in through the browser the first time.

### 4. Check CI

On GitHub, open the **Actions** tab. The `CI` workflow runs two jobs: `test` (about 10
minutes, mostly installing dependencies) and `docker` (about 10 minutes). Both should turn
green. Tests that need data, models or Ollama report as *skipped*: those are not in the
repository by design.

Optionally add the badge to the top of `README.md`:

```markdown
![CI](https://github.com/YOUR-USERNAME/enterprise-intelligence-platform/actions/workflows/ci.yml/badge.svg)
```

### 5. Make the repository page look finished

On the repository page, click the gear next to **About**: add a one-line description
("AI assistant for complaint triage and regulatory research: ML, PyTorch, NLP, RAG with a
local LLM, FastAPI, Streamlit, MLflow, Docker") and topics such as `machine-learning`,
`rag`, `llm`, `fastapi`, `mlops`, `pytorch`, `nlp`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `docker: command not found` / `cannot connect to the Docker daemon` | Start Docker Desktop and wait for *Engine running* |
| Build fails with `certificate verify failed` | You are behind a TLS-inspecting proxy: build with `docker build --secret id=ca,src=C:\path\to\company-ca.crt -t eip:latest .` then `docker compose up -d` |
| `Bind for 127.0.0.1:8000 failed: port is already allocated` | The local API (`run_api.py` or `run_app.bat`) is running: close it |
| `/ready` says the LLM is unreachable from Docker | Ollama on Windows may only accept local connections. Run `setx OLLAMA_HOST 0.0.0.0`, quit and restart Ollama, allow it through the Windows firewall if asked, then `docker compose restart api` |
| `/ready` says the risk model or router is missing | The containers read `artifacts\` from your project folder: train first (`train_ml.py`, `train_nlp.py`) |
| The first question in Docker is slow | It downloads the embedding models into the `hf-cache` volume once |
| CI `test` job fails on GitHub | Open the job log; run `ruff check .` and `pytest -q` locally to reproduce |
| `git push` rejected | The GitHub repository was created with a README: create it empty, or run `git pull --rebase origin main` first |
