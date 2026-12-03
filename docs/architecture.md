# Architecture

The diagrams are PNG images in `docs/images/`, ready to reuse in slides and documents.

## System overview

![System overview](images/overview.png)

| Layer | Components | Why this choice |
| --- | --- | --- |
| Data | Chunked CSV ingestion → Parquet, cleaning, narrative-hash dedupe, leakage guard, time split | 8 GB RAM: never load the archive at once; time split matches how the model is used |
| Prediction | scikit-learn pipelines (TF-IDF + one-hot), LightGBM, PyTorch `EmbeddingBag` model | Sparse text features on CPU; the simplest model that wins is deployed |
| NLP | LinearSVC router; spaCy `en_core_web_sm` + EntityRuler + regex | Fast, explainable, no GPU |
| Retrieval | pypdf / python-docx, token-aware chunking, bge-small-en-v1.5, ChromaDB, MiniLM cross-encoder | Best measured Hit@4 on CPU; reranking fixes the order cheaply |
| Generation | Ollama with qwen3.5:2b (Apache 2.0), thinking off, temperature 0 | Fastest of the free models tested within 8 GB; refuses when unsure |
| Serving | FastAPI (one process, models loaded on first use), Streamlit UI calling the API | One copy of the models in memory; the UI stays light |
| MLOps | MLflow tracking + registry, prediction log, monitor, Docker, GitHub Actions | Reproducible runs, a model that can be audited and watched |

## Answering a question (`POST /v1/ask`)

![Answering a question](images/ask_flow.png)

The LLM sees only the 4 passages and a prompt that requires a citation for every sentence,
or one fixed refusal sentence. The API then checks the answer: citations pointing to
passages that do not exist are removed, reworded refusals are detected, and an answer with
no citation is flagged as unverified.

## Case brief (`POST /v1/brief`)

![Case brief](images/brief_flow.png)

Everything numeric is computed in code before the LLM is called. The LLM writes; four
automatic checks decide what the analyst is warned about.

## Training and evaluation protocol

![Time-based evaluation](images/training.png)

The validation months make every choice (model, hyperparameters, threshold). The test
months are scored once. July 2026 is never used for training or selection: it plays the
role of production data for monitoring.

## Deployment with Docker

![Docker deployment](images/deployment.png)

One image serves both containers (3.7 GB: CPU-only PyTorch, no data inside). Models, the
vector index and reports are mounted from the project folder, so training on Windows and
serving in Docker use the same files. The LLM runs in the Ollama app on the host by default,
because Docker Desktop's default memory share on an 8 GB laptop cannot hold it next to the
API; a `--profile ollama` variant runs it in a container instead.

## Design decisions worth discussing

| Decision | Alternative considered | Why |
| --- | --- | --- |
| Time-based split | Random split | Random splits leak future patterns (company behaviour drifts); measured: CL Holdings changed between periods |
| PR-AUC as the selection metric | Accuracy, ROC-AUC | 19% positives: accuracy rewards predicting "no relief"; PR-AUC tracks the cases we want to find |
| Threshold set for 70% recall on validation | 0.5 | The business goal is to catch most relief cases for review; 0.5 would flag few |
| Logistic regression deployed | LightGBM, PyTorch | Best validation PR-AUC, explainable, 60 ms with SHAP reasons |
| Chunks measured in model tokens | Words | Word-based chunks overflowed the embedding window in 21% of cases |
| Cross-encoder reranking | Embeddings only | Hit@1 0.633 → 0.733 for ~350 ms per question |
| qwen3.5:2b | llama3.2:3b, qwen2.5:3b, qwen3.5:4b | 1.6× faster, Apache 2.0, refused when retrieval missed; 4B ran out of memory |
| Prompt cache off (`LLAMA_ARG_CACHE_RAM=0`) | Default | Memory grew 3.6 → 5.7 GB over 27 questions until the model was killed |
| Models load lazily in the API | Load at startup | Starts in seconds; a missing model disables only its endpoints |
| Completeness check in monitoring | Alert on every period | Recent CFPB data is incomplete and biased to fast responders: a false alarm otherwise |
| No automatic retraining | Retrain on alert | A person should see why data changed before a new model is promoted |
