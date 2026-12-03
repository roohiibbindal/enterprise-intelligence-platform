# Milestone 10 — Streamlit web interface (Windows CMD)

## What we are building

A browser interface for a complaint analyst, on top of the API from Milestone 9:

| Page | What the analyst does |
| --- | --- |
| **Complaint triage** | Paste a complaint → relief probability and queue, the reasons behind the score, routing suggestions, highlighted key facts → one click for an LLM case brief with its automatic checks |
| **Ask the documents** | Ask questions; answers cite file and page, and the passages can be expanded |
| **Documents** | Upload PDF, DOCX or TXT files, see what is indexed, remove a document |
| **System status** | Which components are available, and a model card with the stored test metrics |

![Complaint triage](images/ui_triage.png)

## Design decisions

- **The UI loads no models.** It only calls the API, so it starts in a few seconds and uses
  little memory. The models stay in one place (the API process). On an 8 GB laptop that
  matters: loading them twice would not fit next to Ollama.
- **Every API failure is a readable message.** "API not running" names the command that
  starts it; a missing model or a stopped Ollama shows the API's fix; long LLM calls have
  their own, longer timeout (`LLM_TIMEOUT_SECONDS` + 30 s).
- **The explanation chart** shows the SHAP contribution of each feature on one axis
  centred at zero: red raises the probability, blue lowers it (colours checked for
  colour-blind readers, and the direction is also in the legend and tooltip).
- **Empty fields are visible in the explanation.** Testing showed "state = missing"
  as the largest factor for a complaint scored without a state. The model learned that
  missing values carry information. So the form has a State field and says that empty
  fields count.
- **Highlighted entities are escaped.** Complaint text is shown as HTML with entity
  marks; every piece of text is HTML-escaped first, so text such as `<script>` in a
  complaint is shown, never run.
- **Limits match the API.** The upload box accepts at most 25 MB, the same as the API, so a
  file the API would refuse is refused up front.
- **Local only, no telemetry.** Streamlit listens on 127.0.0.1 and its usage statistics are
  switched off. The "Deploy" button is hidden: this is a local tool.

## Files added

| File | Purpose |
| --- | --- |
| `app/streamlit_app.py` | The four pages |
| `src/eip/ui/client.py` | API client: timeouts, API key, readable errors |
| `src/eip/ui/components.py` | Charts, entity highlighting, brief warnings (unit-tested) |
| `scripts/run_ui.py` | Start the UI |
| `run_app.bat` | Double-click: starts the API and the UI in two windows |
| `docs/images/ui_*.png` | Screenshots taken from the running app |
| `tests/unit/test_ui.py` | 9 tests: helpers, client, and the app itself with a fake API |

Also changed: the API has a new `GET /v1/models` (products and model card), and
`/v1/entities` now returns the normalized text its offsets refer to.

## Steps (Command Prompt)

### Option A: one double-click

In File Explorer, open `C:\p1\enterprise-intelligence-platform` and double-click
**`run_app.bat`**. Two windows open, "EIP API" and "EIP UI", and the browser opens
http://localhost:8501 after a few seconds. Close both windows to stop.

### Option B: two terminals

Terminal 1:

```bat
cd C:\p1\enterprise-intelligence-platform
```

```bat
.venv\Scripts\activate
```

```bat
python scripts\run_api.py
```

Terminal 2 (in VS Code, the **+** button next to the terminal):

```bat
cd C:\p1\enterprise-intelligence-platform
```

```bat
.venv\Scripts\activate
```

```bat
python scripts\run_ui.py
```

Expected in terminal 2:

```
  You can now view your Streamlit app in your browser.

  URL: http://127.0.0.1:8501
```

The browser opens on **Complaint triage**.

### Try it

1. **Complaint triage:** click *Use an example complaint* → *Analyse*. The first time, the
   models load (a few seconds). You get the probability, the reasons chart, routing and
   highlighted facts. Then *Write case brief* (about a minute on a laptop).
2. **Ask the documents:** click one of the example questions, or type your own at the
   bottom. Expand *Passages* to see what the answer was built from.
3. **Documents:** upload one of your own PDFs, then ask a question about it.
4. **System status:** everything should be green; the model card shows your model's
   test metrics.

### Run the tests

```bat
python -m pytest -q
```

## Memory on an 8 GB laptop

Measured on the 2-core test machine except where noted:

| Process | Memory |
| --- | ---: |
| Ollama with qwen3.5:2b (prompt cache off) | 3.6 GB |
| API with all models loaded | 0.95 GB |
| Streamlit UI | 0.2 GB |
| Browser tab (typical, not measured) | 0.2–0.4 GB |

That is about 5 GB, plus Windows and VS Code. Close other programs while using the LLM
features. Do **not** run `evaluate_rag.py` while the API is running: the evaluation loads
its own copy of the search models.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Red box: `Cannot reach the API at http://127.0.0.1:8000` | Start the API (`python scripts\run_api.py`) in another window, then refresh the page |
| `run_app.bat` window closes at once | Run it from Command Prompt to read the message; the `.venv` folder must be in the project folder |
| `Port 8501 is already in use` | A UI is already running: use that browser tab, or `python scripts\run_ui.py --port 8502` |
| "LLM" is not green on System status | Start the Ollama app; see Milestone 8 troubleshooting |
| *Write case brief* or an answer shows a timeout | The laptop is short of memory: close other programs; or raise `LLM_TIMEOUT_SECONDS` in `.env` and restart both windows |
| The page looks stuck with "Running..." | The first request loads the models; wait. Check the API window for errors |
| Changes to `.env` have no effect | Restart both the API and the UI (they read `.env` at start) |
