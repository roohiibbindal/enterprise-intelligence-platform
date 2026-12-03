# Enterprise Intelligence Platform

An AI assistant for the complaint-operations and compliance team of a US financial
institution. It scores incoming consumer complaints for the chance they end in relief,
routes them to the right product team, pulls out the key facts, answers questions from
regulation manuals with page citations, and drafts a case brief for the analyst — then
monitors itself for drift. Everything runs on a laptop CPU, offline, with free models.

It combines classical ML, a PyTorch model, NLP, retrieval-augmented generation with a
local LLM, a FastAPI service, a Streamlit UI, MLflow, monitoring and Docker, built on
**real public data** (CFPB complaints, Sep 2025 – Jul 2026) with a strict time-based
evaluation. Every number below was measured; nothing is illustrative.

![Complaint triage screen](docs/images/ui_triage.png)

## What it does

| Capability | How | Measured result |
| --- | --- | --- |
| **Relief-risk scoring** | TF-IDF + categorical features, logistic regression champion (vs RF, LightGBM, PyTorch), SHAP reasons | Test PR-AUC **0.501** (base rate 0.19); top 20% of scores catch **49%** of relief cases |
| **Product routing** | TF-IDF + LinearSVC over 10 products | Test macro-F1 **0.751**, accuracy **82.8%** |
| **Key facts** | spaCy + rules: amounts, laws, account types, companies | Not formally scored yet (labelling tool included) |
| **Search your documents** | Token-aware chunking, bge-small embeddings, ChromaDB, cross-encoder rerank | Right page in the top 4 for **90%** of 30 questions (MRR 0.808) |
| **Cited answers** | Local LLM (qwen3.5:2b via Ollama) answers only from retrieved passages | **23/30** correct (hand-graded), **10/10** out-of-scope questions refused, 0 uncited answers |
| **Case briefs** | All models + retrieval, written up by the LLM, checked automatically | 0/10 invented numbers; checks flag 4 of 5 weak "rules" sections |
| **Monitoring** | PSI drift, performance, calibration, company drift, data completeness | Unseen July: PR-AUC **0.514** (no decay); found 3 companies whose behaviour changed |

Results for scoring and routing are from the final training run on the author's laptop;
retrieval, answers and monitoring from the 2-core test machine. Reports with every number
are in [`reports/`](reports/) and the milestone guides.

## Architecture

![Architecture overview](docs/images/overview.png)

More diagrams (request flow, case brief, training protocol, Docker deployment) and the
design decisions behind them: [docs/architecture.md](docs/architecture.md).

## Things this project gets right

- **No leakage, honest evaluation.** Time-based splits (train Sep–Feb, select on Mar–Apr,
  test once on May–Jun, monitor on unseen July); fields that reveal the outcome are
  rejected by a guard; the review threshold is chosen on validation, never on test.
- **Simple wins are kept.** The PyTorch model (test PR-AUC 0.471) did not beat logistic
  regression (0.501), so logistic regression is deployed. The report says so.
- **The LLM never computes anything.** Scores, routing and entities come from trained
  models; the LLM only writes, and every number it adds is checked against its inputs.
- **"I don't know" is a feature.** The assistant refused all 10 questions the documents do
  not cover, and every answer cites the passage it came from.
- **Evaluation was checked by hand.** Automatic answer scoring said 25/30; reading every
  answer found 2 false passes, so the reported figure is 23/30.
- **Monitoring that avoids false alarms.** The newest weeks of CFPB data look like severe
  drift but hold a quarter of the usual volume (complaints are published after the company
  responds). The monitor detects incomplete periods instead of raising an alert.
- **Privacy by default.** The prediction log stores no complaint text; secrets live in
  `.env`; the API and UI listen only on this computer unless configured otherwise.

## Quick start (Windows, Command Prompt)

Requires Python 3.12, Git and, for answers and briefs, [Ollama](https://ollama.com/download).
Each step is explained, with expected output, in the milestone guides.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt -r requirements-dev.txt
pip install -e . --no-deps
copy .env.example .env
python scripts\download_data.py
python scripts\build_dataset.py
python scripts\train_ml.py
python scripts\train_nlp.py
python scripts\download_corpus.py
python scripts\ingest_documents.py
ollama pull qwen3.5:2b
run_app.bat
```

`run_app.bat` starts the API (http://127.0.0.1:8000/docs) and the web interface
(http://localhost:8501). Or with Docker, after the data and models exist:

```bat
docker compose up -d --build
```

See [docs/milestone_12_docker.md](docs/milestone_12_docker.md).

## Documentation

| Guide | Topic |
| --- | --- |
| [Architecture](docs/architecture.md) | Diagrams and design decisions |
| [M2 Setup](docs/milestone_02_setup.md) | Python, virtual environment, VS Code |
| [M3 Data](docs/milestone_03_data.md) | CFPB download, cleaning, leakage guard, time split, EDA |
| [M4 ML](docs/milestone_04_ml.md) | Relief-risk models, threshold, SHAP, MLflow registry |
| [M5 Deep learning](docs/milestone_05_dl.md) | PyTorch model, early stopping, MiniLM variant |
| [M6 NLP](docs/milestone_06_nlp.md) | Product router, entity extractor, labelling tool |
| [M7 Retrieval](docs/milestone_07_retrieval.md) | Loading, chunking, embeddings, ChromaDB, reranking, Hit@k |
| [M8 RAG + LLM](docs/milestone_08_rag_llm.md) | Model choice, cited answers, refusals, case briefs, evaluation |
| [M9 API](docs/milestone_09_api.md) | FastAPI service, errors, uploads, API key |
| [M10 UI](docs/milestone_10_ui.md) | Streamlit interface |
| [M11 Monitoring](docs/milestone_11_monitoring.md) | Drift, performance, live traffic, MLflow |
| [M12 Docker](docs/milestone_12_docker.md) | Containers, CI, publishing to GitHub |
| [Portfolio notes](docs/portfolio.md) | Resume bullets, interview talking points, limitations |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/eip/` | Installable package: data, features, ml, dl, nlp, retrieval, rag, genai, llm, api, ui, monitoring |
| `app/` | Streamlit web interface |
| `scripts/` | Command-line entry points (thin wrappers around `eip`) |
| `configs/` | `config.yaml` (every setting and threshold) and `logging.yaml` |
| `tests/` | 230+ unit and integration tests (`pytest`) |
| `eval/` | Hand-written retrieval and RAG evaluation questions |
| `reports/` | Evaluation and monitoring reports produced by the pipelines |
| `Dockerfile`, `docker-compose.yml` | Container image and the API + UI stack |
| `.github/workflows/ci.yml` | Lint, tests and Docker build on every push |
| `data/`, `artifacts/`, `logs/` | Generated locally; not committed |

## Tech stack

Python 3.12 · pandas · scikit-learn · LightGBM · SHAP · PyTorch · spaCy ·
sentence-transformers · ChromaDB · Ollama · FastAPI · Pydantic · Streamlit · Altair ·
MLflow · Docker · GitHub Actions · pytest · ruff.

`requirements.txt` pins every dependency for Python 3.12 on Windows and Linux, with the
CPU-only build of PyTorch; regenerate it with the `uv pip compile` command at the top of
`requirements.in`.

## Data and limitations

Predictive models use the [CFPB Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) (public US government data). The CFPB notes that complaints are not a
statistical sample of consumers' experiences, and that a company's response is not a
finding of fact. The relief probability estimates how similar past complaints ended; it
says nothing about who is right, and the system is designed to assist an analyst, not to
decide cases. The answer evaluation uses 40 questions written by one person; treat
differences of a question or two as noise. Known limitations are listed per milestone.

## License

MIT. See [LICENSE](LICENSE).
