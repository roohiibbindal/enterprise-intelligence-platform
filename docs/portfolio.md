# Portfolio notes

Material for a resume, LinkedIn and interviews. Every figure is measured and can be traced
to a report in `reports/` or a milestone guide; keep it that way when you edit, and update
a number if you retrain.

## One-line summary

AI assistant for complaint triage and regulatory research on real CFPB data: relief-risk
scoring with SHAP explanations, product routing and entity extraction, retrieval-augmented
answers with page citations from a local LLM, served through FastAPI and Streamlit, tracked
in MLflow, monitored for drift, and packaged with Docker. Runs on a CPU laptop.

## Resume bullets

Pick 3–5 for the role. Each one states what was built, how, and a measured result.

**ML Engineer**

- Built an end-to-end ML platform on 6.2M public CFPB complaint records (180k narratives
  after cleaning and de-duplication): chunked ingestion, leakage guard and time-based
  train / validation / test / production splits, so every reported metric reflects
  performance on future data.
- Trained and compared logistic regression, random forest, LightGBM and a PyTorch model
  for complaint relief risk; deployed the best by validation PR-AUC (logistic regression,
  test PR-AUC 0.501 vs 0.19 base rate; the top 20% of scores catch 49% of relief cases),
  with SHAP explanations, MLflow tracking and a model registry.
- Served 6 models (relief risk, router, entity extractor, embedder, reranker, LLM) through a FastAPI service with lazy model loading,
  strict input validation, consistent error contracts and an optional API key; 4–60 ms per
  ML request on CPU, 50 complaints per second in a streaming replay.
- Built drift and performance monitoring (PSI, calibration, company-level concept drift);
  on unseen July data it confirmed no performance decay (PR-AUC 0.514), found three
  companies whose behaviour had changed, and suppressed false alarms from incomplete
  recent data.
- Containerized the stack with Docker Compose (non-root, CPU-only image, health checks) and
  set up GitHub Actions CI for linting, 230+ tests and image builds.

**AI / GenAI Engineer**

- Built a retrieval-augmented assistant over 654 pages of regulatory manuals: token-aware
  chunking, bge-small embeddings in ChromaDB and cross-encoder reranking; the right page is
  among the 4 passages given to the LLM for 90% of 30 hand-checked questions (MRR 0.808).
- Selected a free local LLM (qwen3.5:2b via Ollama) by benchmarking four models for speed,
  memory and grounded behaviour on an 8 GB CPU laptop; diagnosed and fixed a prompt-cache
  memory leak that crashed the model server.
- Enforced grounding: answers cite a passage for every sentence or refuse; on 40 questions
  the assistant answered 23 of 30 correctly (graded by hand) and refused all 10 questions
  outside the documents, with no uncited answers.
- Designed a case-brief generator where trained models compute every fact and the LLM only
  writes, with four automatic checks (unverified numbers, invalid and weak citations,
  uncited rules) that flagged 4 of the 5 weak briefs in an evaluation.

**Data Scientist**

- Framed complaint relief prediction on CFPB data as a ranking problem with a 19% positive
  rate; chose PR-AUC and a recall-70% review threshold on validation data, and reported
  test results once (PR-AUC 0.501, 2.6× the base rate).
- Showed that a PyTorch text model (test PR-AUC 0.471) did not beat a tuned logistic
  regression (0.501) and deployed the simpler model; a frozen-MiniLM variant also tested.
- Built a product router (10 classes, test macro-F1 0.751, accuracy 82.8%) and a rule-plus-
  spaCy entity extractor, with a labelling tool and scoring script ready for evaluation.
- Found and quantified concept drift: one company's relief rate moved from near zero to
  94% while the model still predicted 1%, visible only with a time-based evaluation.

## Interview talking points

Short stories with a decision, the evidence and the outcome.

1. **"Why not a random train/test split?"** Company behaviour changes over time; a random
   split would mix future patterns into training. The time split made CL Holdings' change
   visible (94% relief observed vs 1% predicted), which a random split would hide.
2. **"Your deep learning model lost."** ReliefNet reached validation PR-AUC 0.512 vs
   logistic regression 0.545, and 0.471 vs 0.501 on test. With 60k examples and short
   texts, TF-IDF plus a linear model is hard to beat on CPU; shipping the simpler model was
   the right call, and the comparison is in the report.
3. **"How do you know the RAG answers are right?"** Retrieval is measured on its own
   (Hit@k, MRR on gold pages), then answers with key facts verified against the gold page,
   then every answer was read: the automatic check said 25/30, reading found 2 false passes,
   so 23/30 is reported.
4. **"How do you stop hallucination?"** The LLM only sees retrieved passages, must cite
   each sentence or use one refusal sentence, and the API checks citations; in briefs,
   numbers are computed by models and every number the LLM writes is checked against its
   inputs.
5. **"A production incident you debugged."** The local LLM server crashed after 27
   questions. Logs showed resident memory growing from 3.6 to 5.7 GB; the cause was the
   llama.cpp prompt cache (about 70 MB per prompt, 8 GB limit). Disabling it kept memory
   flat for all 40 questions.
6. **"Tell me about a false alarm."** The newest two weeks of data showed company PSI above
   2. They had a quarter of the usual volume and were dominated by large banks: the CFPB
   publishes complaints after the company responds. The monitor now measures completeness
   and treats such periods as provisional.
7. **"A bug your tests caught."** A unit test showed that 150 stable scores produce PSI
   0.108 from sampling noise alone (expected about (bins − 1) / n), which would trigger a
   false warning; live drift now needs at least 500 scores.
8. **"Docker surprises?"** LightGBM needed `libgomp1` in the slim Linux image; MLflow
   stores absolute artifact paths, so a Windows-created store cannot be written from
   Linux containers. Both were found by running the containers, not by reading the code.

## Limitations (say them before you are asked)

- Complaints are not a representative sample of consumers, and a company's response is
  not a finding of fact; the relief probability describes past outcomes, not merit.
- Relief-risk PR-AUC of 0.50 is useful for ranking a review queue, not for automatic
  decisions.
- The RAG evaluation is 40 questions written by one person; differences of one or two
  questions are noise. A 2B model over-refuses: 3 answerable questions were refused even
  though the right page was retrieved.
- Case-brief "Relevant rules" sections were faithful and relevant in about 4 of 10; a
  narrative is a weak search query for exam manuals.
- The entity extractor has no measured score yet: the labelling tool and scoring script
  are built, but the 50-narrative answer key was not completed.
- Monitoring and retraining are batch jobs; there is no automated retraining by design.

## What I would do next

- A labelled set of real analyst questions, and a prompt-v2 evaluated on new questions.
- A relevance gate for briefs using the reranker score (all scores were negative for the
  briefs whose passages did not fit).
- Per-company recency features or more frequent retraining to absorb company drift.
- Scheduled monitoring with alerts (Task Scheduler or a container cron job).

## LinkedIn post (draft — rewrite in your own voice)

> I spent the last few weeks building an AI assistant for complaint triage on real CFPB
> data, entirely on an 8 GB laptop with no GPU and no paid APIs.
>
> It scores complaints for relief risk (with SHAP reasons), routes them, extracts key facts,
> answers regulatory questions with page citations from a local LLM, and monitors itself
> for drift. FastAPI, Streamlit, MLflow, Docker, CI.
>
> Three things I learned:
> 1. A tuned logistic regression beat my PyTorch model (PR-AUC 0.501 vs 0.471). I shipped
>    the simple one.
> 2. "I don't know" is a feature: the assistant refused all 10 out-of-scope questions, and
>    reading every answer by hand moved my accuracy from 25/30 to 23/30.
> 3. The scariest drift alert was a data artefact: the newest CFPB data is incomplete and
>    skewed to fast-responding banks. The monitor now checks completeness first.
>
> Code, diagrams and every evaluation report: [link to your repository]
