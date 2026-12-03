# Milestone 7 — Embeddings, vector database and retrieval (Windows CMD)

## What we are building

The "R" in RAG: given a question, find the few passages in *your* documents that answer it,
with the file name and page so every answer can be cited. Milestone 8 hands these passages to
the local LLM (Ollama) to write the answer.

```
PDF / DOCX / TXT ──► load + clean ──► chunk (≤240 tokens) ──► embed (bge-small) ──► ChromaDB
                                                                                  │
question ──► embed (with query prefix) ──► top 10 by cosine ──► cross-encoder rerank ──► top 4
```

Everything runs on CPU with 8 GB RAM. Peak memory while indexing the starter corpus was
about 1.4 GB.

## Files added

| File | Purpose |
| --- | --- |
| `src/eip/retrieval/loaders.py` | Read PDF (pypdf), DOCX (python-docx, split at headings, tables kept) and TXT. Clean the text |
| `src/eip/retrieval/chunking.py` | Sentence-aware, page-bounded chunks with overlap, measured in real model tokens |
| `src/eip/embeddings/encoder.py` | `TextEmbedder`: sentence-transformers wrapper (query prefix, normalized float32 vectors) |
| `src/eip/retrieval/vector_store.py` | ChromaDB persistent store: one cosine collection per embedding model |
| `src/eip/retrieval/reranker.py` | Cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) |
| `src/eip/retrieval/retriever.py` | Search → rerank → top 4, built from `config.yaml` |
| `src/eip/retrieval/ingest.py` | Ingest one file; skips files already indexed (by content hash); never crashes on a bad file |
| `src/eip/retrieval/corpus.py` | Download the starter corpus and check its SHA-256 hashes |
| `src/eip/retrieval/evaluate.py` | Hit@k / MRR benchmark |
| `eval/rag_eval_set.jsonl` | 40 hand-written questions: 30 answerable (gold file + page), 10 not answerable |
| `scripts/download_corpus.py`, `ingest_documents.py`, `search.py`, `evaluate_retrieval.py` | Command-line entry points |
| `tests/unit/test_retrieval_loading.py`, `tests/unit/test_retrieval_store.py`, `tests/integration/test_rag_retrieval.py` | Tests |

## The starter corpus

Five public CFPB examination procedures (US government works) that match the complaint
products of Milestones 3–6: EFTA (bank transfers and debit cards), FDCPA (debt collection),
FCRA (credit reports), TILA (credit cards and mortgages) and UDAAP. 654 pages in all. Their
file names and SHA-256 hashes are in `configs/config.yaml` under `rag.starter_corpus`.

You can add your own PDF, DOCX or TXT files at any time (step 3).

## Steps (Command Prompt, project folder, venv active)

```bat
cd C:\p1\enterprise-intelligence-platform
```

```bat
.venv\Scripts\activate
```

### 1. Download the starter documents

```bat
python scripts\download_corpus.py
```

Expected last line: `5 starter documents ready in ...\data\documents\starter`. Running it
again prints `Present and verified: <file>` for each file instead of downloading
(`--force` downloads again).

### 2. Index them

```bat
python scripts\ingest_documents.py
```

The first run downloads the embedding model (roughly 130 MB) to your Hugging Face cache;
the reranker (roughly 90 MB) downloads on the first search.
Expected at the end (seconds vary by machine):

```
added    102012_cfpb_fair-credit-reporting-act-fcra_procedures.pdf   86 pages, 242 chunks, ...s
added    cfpb_fair-debt-collection-practices-act-fdcpa-procedures_2022-12.pdf   15 pages, 37 chunks, ...s
added    cfpb_supervision-and-examination-manual_efta-exam-...pdf   153 pages, 469 chunks, ...s
added    cfpb_supervision-and-examination-manual_tila-exam-...pdf   382 pages, 1293 chunks, ...s
added    cfpb_unfair-deceptive-abusive-acts-practices-udaaps_procedures_2023-09.pdf   18 pages, 47 chunks, ...s
Store now holds 2088 chunks
```

On the 2-core test machine this took about 166 seconds. Run it again and every file says
`skipped ... already indexed`. The index lives in `artifacts\chroma\`.

### 3. Add your own documents (optional)

Put files anywhere under `data\documents\` and run step 2 again, or give paths directly:

```bat
python scripts\ingest_documents.py "C:\Users\you\Documents\card_policy.pdf"
```

Manage the index:

```bat
python scripts\ingest_documents.py --list
```

```bat
python scripts\ingest_documents.py --delete 6e9d2e8cbc24e5d8
```

```bat
python scripts\ingest_documents.py --reset
```

The ID is the first 16 characters of the file's SHA-256, so renaming a file does not create a
duplicate. Scanned PDFs with no text layer are reported as `failed ... no extractable text`
(OCR is out of scope).

### 4. Search

```bat
python scripts\search.py "Can a debt collector call me at work?"
```

Expected first result (real output):

```
[1] cfpb_fair-debt-collection-practices-act-fdcpa-procedures_2022-12.pdf p. 4 (similarity 0.766, rerank +4.14)
A debt collector may not communicate or attempt to communicate with a consumer at the consumer's
place of employment if the collector knows or has reason to know that the employer prohibits such
contacts. ...
```

Options: `--k 8` returns more passages; `--no-rerank` shows the raw vector-search order.

### 5. Measure retrieval quality

```bat
python scripts\evaluate_retrieval.py
```

It indexes the starter corpus with two embedding models into `artifacts\chroma_eval\`
(first run: a few minutes per model), asks the 30 answerable questions with and without
reranking and writes `reports\rag\retrieval_eval.md` and `.json`. A passage counts only if it
comes from the gold page. Measured results:

| Embedding model | Rerank | Hit@1 | Hit@4 | Hit@10 | MRR@10 | ms/query |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all-MiniLM-L6-v2 | no | 0.500 | 0.667 | 0.867 | 0.605 | ~190 |
| all-MiniLM-L6-v2 | yes | 0.667 | 0.867 | 0.867 | 0.744 | ~420 |
| bge-small-en-v1.5 | no | 0.633 | 0.833 | 0.933 | 0.735 | ~55 |
| **bge-small-en-v1.5** | **yes** | **0.733** | **0.900** | **0.933** | **0.808** | ~420 |

Your milliseconds will differ with your CPU; the hit rates should match (tiny floating-point
differences between machines can move a borderline question).

### 6. Run the tests

```bat
python -m pytest -q
```

The retrieval unit tests use a fake embedder and real ChromaDB in a temporary folder.
`tests\integration\test_rag_retrieval.py` uses the real models and is skipped until step 2
has downloaded them.

## What the numbers say

- **bge-small + reranking is the configuration we use** (`config.yaml`): 27 of 30 questions
  have a gold-page passage among the 4 passages the LLM will see. Reranking helps both models
  (Hit@1 +0.10 to +0.17) because a cross-encoder reads question and passage together.
- **Reranking costs ~350 ms per question** on CPU. Small next to the LLM's generation time
  in Milestone 8, so it stays on.
- **Two questions are still missed by the best setup** (A08 recurring-payment disclosures,
  A26 trailing interest). The answer pages exist; the wording of the question and the page
  differ too much. These are real misses and are left in the set.
- **Why reranking only re-orders 10 candidates:** Hit@10 caps what reranking can achieve
  (0.933). Raising `top_k` makes every question slower.

## Decisions and findings worth knowing

- **Chunks are measured in real tokens, not words.** A first version counted words and 21%
  of chunks were longer than MiniLM's 256-token window, so their ends were silently cut off
  before embedding. Chunking now uses the embedding model's own tokenizer (limit 240 tokens,
  40 overlap; the longest chunk is 242 tokens including the two special tokens).
- **Chunks never cross a page,** so each citation is exactly one page.
- **Text cleaning:** lines that repeat on at least half the pages (running headers and
  footers) are removed, words broken by a hyphen at a line end are re-joined, and pypdf's
  split words like `tw o` are re-joined only when the joined word appears elsewhere in the
  same document. That rule avoids merging real word pairs such as "new loan".
- **One evaluation label was corrected after checking the PDF.** A07 (overdraft opt-in) is
  also answered on EFTA page 19, not only page 1; the gold pages became [1, 19]. An
  unanswerable question about parking was replaced because the corpus does mention it.
  Every answerable question's evidence was checked against its gold page with a regular
  expression, and every unanswerable one was checked to be absent from the whole corpus.
- **The 10 unanswerable questions are not used yet.** Milestone 8 uses them to measure how
  often the assistant correctly says "the documents do not answer this".

## Known limitations

- pypdf still leaves some split words the repair cannot prove (e.g. `provisiona lly`).
  Embeddings are robust to this; it only looks untidy when a passage is displayed.
- Scanned (image-only) PDFs are rejected rather than OCR'd.
- The evaluation set is 30 questions written by one person; treat differences of one or two
  questions (0.033–0.067) as noise.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `... differs from the recorded version` warning from `download_corpus.py` | The CFPB re-published the file. Retrieval still works; the evaluation pages may no longer match. Keep the warning in mind when comparing numbers |
| `The store is empty` from `search.py` | Run step 2 first |
| `Warning: You are sending unauthenticated requests to the HF Hub` | Harmless. A free `HF_TOKEN` environment variable only raises download rate limits |
| `No modules.json found for cross-encoder/...` | Harmless message from sentence-transformers when loading a cross-encoder |
| Model download fails behind a proxy | Set `HTTPS_PROXY` in CMD (`set HTTPS_PROXY=http://proxy:port`) and run again. Once cached, no internet is needed |
| `failed ... no extractable text` | The PDF is a scan. Export it with a text layer, or use a DOCX/TXT version |
| You changed `embedding_model` in `config.yaml` | A new collection is created for the new model; run step 2 again. The old one stays until `--reset` |
| `PermissionError` on `artifacts\chroma` | Another Python process (an open search or a test run) is using it. Close it and try again |
