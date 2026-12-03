# Milestone 8 — RAG with a local LLM, and complaint case briefs (Windows CMD)

## What we are building

Two GenAI features on top of everything built so far, all running free and offline:

1. **Question answering over your documents (RAG).** Retrieve the 4 best passages
   (Milestone 7), give them to a local LLM, and get a short answer where every sentence
   cites a passage by number: file and page. When the passages do not contain the answer,
   the assistant says so instead of guessing.
2. **Complaint case brief.** For one complaint narrative, run the product router and
   entity extractor (M6), the relief-risk model with SHAP reasons (M4) and retrieval (M7),
   then have the LLM write a four-part brief for an analyst. The models produce the facts;
   the LLM only writes them up, and its output is checked automatically.

```
question ─► retrieve + rerank (M7) ─► 4 passages ─► LLM (Ollama, qwen3.5:2b) ─► answer [n]
                                                                          └► citation + refusal checks

narrative ─► router (M6) ─┐
          ─► entities (M6) ├─► facts ─┐
          ─► risk + SHAP (M4) ┘        ├─► LLM ─► brief ─► number check + citation-overlap check
          ─► retrieval (M7) ──────────┘
```

## Choosing the LLM

All candidates are free Ollama models. Each was given the same 13 questions (8 answerable,
5 not), the same passages and the same prompt, on a 2-core, ~7 GB RAM machine:

| Model | Licence | Seconds per answer | RAM | Cited a gold passage | Refused unanswerable |
| --- | --- | ---: | ---: | ---: | ---: |
| **qwen3.5:2b** (chosen) | Apache 2.0 | **16** | 4.4 GB* | 6/7 | 5/5 |
| qwen2.5:3b | Qwen Research (non-commercial) | 25 | 2.9 GB | 6/7 | 5/5 |
| llama3.2:3b | Llama 3.2 Community | 27 | 4.3 GB | 7/7 | 5/5 |
| qwen3.5:4b | Apache 2.0 | 55 | 5.7 GB | stopped: out of memory | — |
| qwen3.5:2b-q4_K_M | Apache 2.0 | 18 | 3.4 GB | 4/7 (3 wrong refusals) | 5/5 |

\*3.6 GB once the prompt cache is switched off (step 1 below).

qwen3.5:2b is the fastest, has the most permissive licence, and was the only one of the
three 2–3B models that said "the documents do not answer this" when retrieval had missed
the right page, instead of answering from the wrong one. The smaller 4-bit build saves memory but refused answerable
questions, so it was dropped. Seven answerable questions are too few to separate the models
on accuracy; that is measured properly below on all 40 questions.

**Low on memory?** Set `LLM_MODEL=qwen2.5:3b` in `.env` (2.9 GB). Note its licence does
not allow commercial use.

## Files added

| File | Purpose |
| --- | --- |
| `src/eip/llm/client.py` | Ollama and OpenAI-compatible chat clients; clear errors for "not running", "model not pulled", timeouts and crashes |
| `src/eip/rag/prompts.py` | The answer prompt (`rag-v1`) and passage formatting |
| `src/eip/rag/assistant.py` | Retrieve → prompt → answer; parses citations, detects refusals, flags uncited answers |
| `src/eip/rag/evaluate.py` | Scoring and reports for the 40-question evaluation |
| `src/eip/genai/case_brief.py` | Case brief: all models + retrieval + LLM, with a number check and a citation-overlap check |
| `scripts/check_llm.py`, `ask.py`, `evaluate_rag.py`, `case_brief.py` | Commands |
| `configs/config.yaml` (`llm:` section) | Temperature 0, seed, max 350 tokens, 4,096-token context, thinking off |
| `eval/rag_eval_set.jsonl` | Each answerable question now has `key_facts` (see evaluation) |
| `tests/unit/test_llm_client.py`, `test_rag_answer.py`, `test_case_brief.py`, `tests/integration/test_rag_llm.py` | Tests |

## Steps (Command Prompt)

### 1. Install Ollama and switch off its prompt cache

Download and install Ollama for Windows from https://ollama.com/download. Then, in
Command Prompt:

```bat
setx LLAMA_ARG_CACHE_RAM 0
```

Expected: `SUCCESS: Specified value was saved.`

**Why:** Ollama's engine keeps a copy of every recent prompt in memory (about 70 MB each,
limit 8 GB). During testing, memory grew from 3.6 GB to 5.7 GB over 27 questions and the
operating system killed the model. With the cache off, memory stayed flat at 3.6 GB for all
40 questions. Our prompts never repeat, so the cache gives no benefit here.

Now **quit Ollama** (right-click the llama icon by the clock → Quit Ollama), start it again
from the Start menu, and **close and reopen VS Code / Command Prompt** so both see the new
setting.

The memory measurements were made on Linux. To confirm the setting reached Ollama on
Windows, run step 3 below once, then:

```bat
findstr /C:"prompt cache is disabled" "%LOCALAPPDATA%\Ollama\server.log"
```

A matching line means the cache is off. No output means Ollama was not restarted after
`setx`.

### 2. Download the model and update `.env`

```bat
cd C:\p1\enterprise-intelligence-platform
```

```bat
.venv\Scripts\activate
```

```bat
ollama pull qwen3.5:2b
```

Open `.env` in VS Code and change these two lines (your `.env` was copied in Milestone 2
when the default was still `llama3.2:3b`):

```
LLM_MODEL=qwen3.5:2b
LLM_TIMEOUT_SECONDS=300
```

### 3. Check the LLM

```bat
python scripts\check_llm.py
```

Expected (the first call loads the model and can take a minute or two):

```
Provider ollama at http://localhost:11434, model qwen3.5:2b
Model is available. Sending a test prompt (the first one loads the model)...
Reply: 'LLM is working' in ... s
```

### 4. Ask questions

Milestone 7's index must exist (`python scripts\ingest_documents.py`).

```bat
python scripts\ask.py "Can a debt collector call me at work?"
```

Real output from the test machine:

```
A debt collector may not call you at your place of employment if they know or have reason to know
that your employer prohibits such contacts [1]. They must also assume that communications between
9:00 p.m. and 8:00 a.m. in your time zone are inconvenient unless you specifically state otherwise
[1].

Sources:
  [1] cfpb_fair-debt-collection-practices-act-fdcpa-procedures_2022-12.pdf, p. 4

(qwen3.5:2b, 25.6 s)
```

A question the documents cannot answer:

```bat
python scripts\ask.py "What is the contribution limit for a Roth IRA this year?"
```

```
The provided documents do not answer this question.
```

Add `--json` for the full result (passages, citations, timings, token counts).

### 5. Evaluate on all 40 questions

```bat
python scripts\evaluate_rag.py
```

About 12 minutes on the 2-core test machine (`--limit 5` for a quick check). It writes
`reports\rag\rag_eval.md`, `rag_answers.md` (every answer, for reading) and `rag_eval.json`,
and logs the run to MLflow under the experiment `rag-eval`.

### 6. Write case briefs

```bat
python scripts\case_brief.py --from-test 0
```

```bat
python scripts\case_brief.py --text "I disputed a $450 charge on my credit card in March and the bank never investigated"
```

```bat
python scripts\case_brief.py --evaluate 10
```

The last one writes `reports\genai\case_briefs.md` with 10 random test complaints. Each brief
takes about 45 seconds.

### 7. Tests

```bat
python -m pytest -q
```

The LLM tests use fake HTTP servers, so they pass without Ollama.
`tests\integration\test_rag_llm.py` asks two real questions and is skipped when Ollama or
the model is not available.

## How answers are evaluated

The 30 answerable questions have hand-written **key facts**, short patterns a correct answer
must contain (for A03: `10 business days`). Each one was checked to appear on the gold page.

- **correct:** not a refusal, and every key fact is in the answer.
- **supported:** correct, and every key fact is also in the passages the answer cites, so
  the fact came from the documents and not the model's memory.
- **refusal:** the configured sentence, or a rewording in the first sentence ("the provided
  documents do not contain..."). The first version matched only the exact sentence. Reading
  the answers showed two reworded refusals counted as answers, so the detector was widened
  and the run repeated.

Key-fact matching is lenient: it shows the deciding fact is present, not that the answer
is right. So every answer was also **read and graded by hand** against the reference
answer.

## Results (qwen3.5:2b, prompt rag-v1, temperature 0)

| Measure | Automatic | Read by hand |
| --- | ---: | ---: |
| Answerable questions answered correctly | 25/30 (83%) | **23/30 (77%)** |
| ... supported by the cited passages | 25/30 (83%) | |
| Answerable questions refused | 4/30 | 4/30 |
| Unanswerable questions correctly refused | **10/10** | 10/10 |
| Answers with no citation | 0 of 26 | |
| Answers citing a passage that does not exist | 0 of 26 | |
| Answers that cite the gold passage, when retrieved | 96% | |
| Seconds per question, median / p90 | 15.7 / 19.6 | |
| Generation speed | 10.2 tokens/s | |

Peak model memory over the 40 questions: 3.66 GB. Verdicts were identical across repeated
runs (temperature 0, fixed seed).

**Where hand-grading differs:** A03 leads with "45 days" (the period with provisional
credit) instead of the asked-for 10 business days. "10 business days" appears later in
another context, so the key-fact check passed it. A19 defines a "consumer report" instead of
a "direct dispute" and passed because it mentions the furnisher. Both are wrong.

**What the misses say:**

- **Over-refusal is the main weakness.** A16, A20 and A23 were refused although the
  gold page was among the 4 passages. A 2B model is cautious when the answer is spread
  over a passage or phrased differently from the question. The opposite failure (answering
  questions the documents do not cover) did not happen once in 10.
- **A08's refusal is correct behaviour:** retrieval had missed the gold page (Milestone 7),
  and the model said the passages do not answer instead of inventing.
- **The prompt was not tuned on these questions.** Changing it to fix the misses and then
  re-scoring on the same 40 questions would overstate how well it works. A fair next step
  is a new prompt version (`rag-v2`) checked on new questions.

## Case briefs: results on 10 random test complaints

| Check | Result |
| --- | ---: |
| Brief has all four sections | 10/10 |
| Product routed correctly (router, M6) | 8/10 |
| Brief cites at least one passage | 8/10 |
| Cites a passage that does not exist | 0/10 |
| States a number that is not in its inputs | 0/10 |
| Has at least one weakly supported citation | 4/10 |
| Seconds per brief (median) | 44 |

Reading all ten (`reports\genai\case_briefs.md`): **summaries and key facts were accurate
in nearly all of them**, and the risk figure was always reported as given. The **"Relevant
rules" section is the weak part.** It was relevant and faithful in about 4 of 10. In 2
it misstated or invented a rule (one claims an FCRA rule that is not in the cited passage).
In 3 it leaned on passages that do not fit the complaint (for example, mortgage Loan
Estimate rules for a vehicle loan). In 1 it correctly said no passage applies. The cause is
partly retrieval: a complaint narrative is a poor search query for exam manuals.

The **citation-overlap check** flags a sentence when fewer than half of its content words
appear in the passage it cites. It flagged 4 of the 5 briefs with a problem rules section,
and none of the others. The one it missed is faithful to its passages; the passages just do
not fit the complaint, which word overlap cannot detect. On the Q&A answers it flagged 3 of 56 cited sentences,
all loose paraphrases rather than errors. Treat a flag as "read this sentence against the
source", not as proof.

**Repeatability.** Q&A verdicts were identical across both complete evaluation runs (and the 26 questions of an earlier run that stopped). Briefs were not
quite: between two runs, 1 of the 10 briefs got a different set of passages and therefore
a different text. For that complaint all 10 retrieval candidates are weak matches
(similarity 0.703–0.712, every rerank score negative), so tiny differences in Chroma's
approximate nearest-neighbour search change which are kept. Repeated retrieval has given
identical passages since. Negative rerank scores could signal "no passage really applies"
to the brief; choosing that cut-off needs labelled briefs, so it is left as a next step.

The brief is a **first draft for an analyst**, never a decision. The UI (Milestone 10)
will show the checks next to each brief.

## Safety and design decisions

- **The LLM never computes anything.** Risk, routing and entities come from the trained
  models; the LLM writes them up, and numbers it adds are flagged.
- **Prompt injection:** documents and narratives go inside `<passage>` / `<narrative>`
  tags, and the prompt says to ignore instructions inside them. This reduces the risk; it
  does not remove it, so answers are always shown with their sources.
- **No credentials:** Ollama needs none. For a hosted model, set `LLM_PROVIDER=
  openai_compatible`, `LLM_BASE_URL` and `LLM_API_KEY` in `.env` (never in code). The key is
  stored as a secret and never logged.
- **No LLM? It still works.** `LLM_PROVIDER=none` returns the retrieved passages (Q&A) or a
  template brief from the model outputs.
- **Thinking mode off:** qwen3.5 can reason step by step before answering; on a CPU that
  multiplies the time, so `think: false` is set in `config.yaml`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `'ollama' is not recognized` | Install Ollama, then close and reopen VS Code / Command Prompt. Or run `"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"` directly |
| `Cannot reach Ollama at http://localhost:11434` | Start the Ollama app (llama icon by the clock) |
| `Model 'qwen3.5:2b' is not downloaded` | `ollama pull qwen3.5:2b` |
| `Provider ollama ... model llama3.2:3b` in `check_llm` output | Your `.env` still has the old model: edit `LLM_MODEL` (step 2) |
| `Ollama error 500 ... unexpected EOF` | The model ran out of memory. Do step 1, restart Ollama, close other programs, or use `qwen2.5:3b` |
| `Ollama did not answer within 300 s` | The first call loads the model. Run again, or raise `LLM_TIMEOUT_SECONDS` in `.env` |
| Every answer is "The documents do not answer this question." | Check that the index has your documents: `python scripts\ingest_documents.py --list` |
| `setx` worked but memory still grows | Ollama was not restarted after `setx`. Quit it from the tray icon and start it again |
| `Relief-risk model not available` in a brief | Train it: `python scripts\train_ml.py` (the brief still works without it) |
