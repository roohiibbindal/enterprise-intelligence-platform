# Milestone 9 — FastAPI service (Windows CMD)

## What we are building

One local HTTP API in front of everything built so far. The Streamlit UI (Milestone 10)
and any other program (a script, Postman, another team's system) use the models
through it, without importing Python code or loading models themselves.

| Endpoint | What it does | Built in |
| --- | --- | --- |
| `GET /health` | Is the process up? Loads nothing | M9 |
| `GET /ready` | Which components can serve, and the command that fixes each one that cannot | M9 |
| `POST /v1/risk` | Relief probability, priority flag, threshold, SHAP reasons | M4 |
| `POST /v1/route` | Product team suggestions, best first | M6 |
| `POST /v1/entities` | Amounts, laws, account types, organizations | M6 |
| `POST /v1/search` | Best passages from the indexed documents (no LLM) | M7 |
| `POST /v1/ask` | Cited answer, or "the documents do not answer" | M8 |
| `POST /v1/brief` | Case brief with automatic checks | M8 |
| `GET /v1/documents` | Indexed documents | M7 |
| `POST /v1/documents` | Upload and index a PDF, DOCX or TXT | M7 |
| `DELETE /v1/documents/{doc_id}` | Remove a document from the index | M7 |

Interactive documentation (try every endpoint in the browser) is generated automatically
at http://127.0.0.1:8000/docs.

## Design decisions

- **Models load on first use, once.** The API starts in seconds; the first request to an
  endpoint loads its model, later requests reuse it. A lock per model stops two
  simultaneous first requests from loading it twice.
- **A missing model disables only its endpoints.** No trained router? `/v1/route` answers
  `503` with `Run: python scripts\train_nlp.py`; everything else keeps working. `/ready`
  lists what is missing.
- **One error format everywhere.** Every error, including validation errors and unknown
  URLs, has the same JSON shape: `{"error": ..., "detail": ..., "request_id": ...}`.
  `422` = bad input, `503` = a dependency is missing (model not trained, Ollama not
  running), `401` = wrong API key, `413` = upload too large.
- **Strict inputs.** Misspelled fields are rejected instead of silently ignored (a typo in
  `prodcut` would otherwise score the complaint without its product). Lengths are capped
  (`api:` in `config.yaml`).
- **Slow calls do not block the service.** Endpoints run in a thread pool, so `/health`
  answers while an LLM call takes 20 seconds.
- **One worker process.** Models live in the process's memory (about 950 MB with all of
  them loaded, plus Ollama separately). A second worker would load everything again.
- **Every response carries `X-Request-ID`** (send your own or get one) and
  `X-Process-Time-Ms`, and each request is logged to `logs\api.log` with the same ID.
- **Prediction log for monitoring.** Each risk, routing, answer and brief result is
  appended to `logs\predictions.jsonl` (used in Milestone 11). **Complaint text is never
  stored**: only a SHA-256 prefix, its length and the model outputs.
- **Uploads are safe by construction.** File names are reduced to safe characters (no
  `..\..\` paths); each upload is stored as `data\documents\uploads\<doc_id>\<name>` so two
  files with the same name cannot overwrite each other; size is capped at 25 MB; failed
  files are not kept; uploading the same content twice is detected by its hash.
- **Optional API key.** With `API_HOST=127.0.0.1` (the default) only your own computer can
  reach the API, so no key is needed. Before exposing it on a network, set `API_KEY` in
  `.env`; every `/v1` request must then send it as the `X-API-Key` header (`/health` stays
  open for health checks). The key is compared in constant time and never logged.

## Files added

| File | Purpose |
| --- | --- |
| `src/eip/api/app.py` | The FastAPI app: endpoints, errors, request IDs, API key |
| `src/eip/api/schemas.py` | Request and response models (validation, limits, examples for /docs) |
| `src/eip/api/services.py` | Loads each model once, on first use; uploads and deletion; readiness |
| `src/eip/monitoring/prediction_log.py` | Append-only JSONL log of model outputs (no complaint text) |
| `scripts/run_api.py` | Start the API |
| `tests/unit/test_api.py` | 16 tests with fake models and a fake LLM |
| `tests/integration/test_api_real.py` | The real trained models through the API |

Also changed in this milestone:

- **`scripts\evaluate_rag.py --resume`.** Each finished question is saved to
  `reports\rag\rag_eval_progress.jsonl`. If a run stops (timeout, crash, closed laptop),
  `--resume` continues where it stopped. Answers saved with a different model or prompt are
  not reused.
- **Entity extractor fix (Milestone 6).** "Regulation E." at the end of a sentence was
  missed, because spaCy reads "E." as one token, like an initial. Patterns now cover it
  (Reg E, Reg Z, Reg F ...). If you have finished your NER labels, run
  `python scripts\train_nlp.py --ner-only` again: the scores can only change where a
  sentence ended in such a regulation.
- **Case-brief check.** A "Relevant rules" section that states rules without citing any
  passage is now flagged (`rules_uncited`). Testing the API found one: it quoted a TILA
  tolerance rule that does not fit the complaint, without a citation, so the
  citation-overlap check had nothing to test.

## Steps (Command Prompt)

```bat
cd C:\p1\enterprise-intelligence-platform
```

```bat
.venv\Scripts\activate
```

### 1. Start the API

```bat
python scripts\run_api.py
```

Expected:

```
... | run_api | Docs: http://127.0.0.1:8000/docs
... | eip.api | API ready (models load on first use)
```

Leave this window open: the API runs until you press **Ctrl+C**. Open a **second**
Command Prompt (or a second VS Code terminal with the **+** button) for the next steps,
and activate the venv there too.

### 2. Try it in the browser

Open http://127.0.0.1:8000/docs. Click an endpoint → **Try it out** → **Execute**. The
examples are pre-filled.

### 3. Check readiness

```bat
curl http://127.0.0.1:8000/ready
```

(`curl` is built into Windows 10 and 11.) Every component should say `"available":true`.
Anything else says what to run.

### 4. Call the models from Command Prompt

In CMD, JSON needs its inner quotes escaped with `\"`. Each command is one line.

```bat
curl -X POST http://127.0.0.1:8000/v1/route -H "Content-Type: application/json" -d "{\"narrative\": \"A debt collector keeps calling me at work about a debt I already paid.\"}"
```

Expected: `{"suggestions":[{"product":"Debt collection","score":0.8...`

```bat
curl -X POST http://127.0.0.1:8000/v1/risk -H "Content-Type: application/json" -d "{\"narrative\": \"I was charged a {$35.00} overdraft fee twice on the same day and the bank refuses to refund it.\", \"product\": \"Checking or savings account\"}"
```

```bat
curl -X POST http://127.0.0.1:8000/v1/ask -H "Content-Type: application/json" -d "{\"question\": \"Can a debt collector call me at work?\"}"
```

Upload a document of your own (any PDF, DOCX or TXT):

```bat
curl -X POST http://127.0.0.1:8000/v1/documents -F "file=@C:\Users\you\Documents\policy.pdf"
```

Expected: `{"filename":"policy.pdf","status":"added","doc_id":"...","pages":...}`. Then
ask a question about it with `/v1/ask`.

### 5. Run the tests

```bat
python -m pytest -q
```

## Measured performance (2-core test machine, all models loaded)

| Endpoint | First call (loads the model) | Later calls |
| --- | ---: | ---: |
| `/v1/risk` (with SHAP reasons) | 0.2 s | 60 ms |
| `/v1/route` | 0.2 s | 4 ms |
| `/v1/entities` | 2.0 s | 8 ms |
| `/v1/search` | 4.9 s | 0.4 s |
| `/v1/ask` | | 18 s (the LLM) |
| `/v1/brief` | | 40 s (the LLM) |

API process memory with all models loaded: about 950 MB (Ollama's 3.6 GB is separate).
Expect slower numbers on a laptop that is also running other programs.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `[Errno 10048] ... only one usage of each socket address` | Port 8000 is in use, probably by an API you started earlier. Close that window, or run `python scripts\run_api.py --port 8001` |
| `curl: (7) Failed to connect` | The API is not running: start it (step 1) in another window |
| `503` with `Cannot reach Ollama` | Start the Ollama app. Other endpoints keep working |
| `503` with `Run: python scripts\train_ml.py` (or `train_nlp.py`) | That model is not trained on this computer |
| `422` with `Extra inputs are not permitted` | A field name is misspelled; see /docs for the exact names |
| `401 Missing or wrong X-API-Key` | `API_KEY` is set in `.env`; add `-H "X-API-Key: <your key>"` to the request |
| JSON errors from curl in CMD | Inner quotes must be `\"`, and the whole body in outer `"..."`. Easier: use /docs in the browser |
| The first `/v1/search` or `/v1/ask` is slow | It loads the embedding model and reranker once; later calls are fast |
