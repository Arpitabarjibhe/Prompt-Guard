# Prompt Injection Firewall: Build Spec

## 0. Instructions for the coding agent
- This is a student portfolio project, **not production**. Keep it small and readable.
- Build **one phase at a time** (section 9). After each phase, run it, show the results, explain the key code in simple words, and wait for approval.
- Never invent metrics. Every number in the README must come from a script in this repo.
- Check each dataset's real columns, splits and licence before writing loaders.
- No secrets in code. Use `.env` and commit only `.env.example`.
- Pin dependency versions. Do not add features outside this spec.

## 1. Goal
A FastAPI service that checks text before it reaches an LLM and returns `allow`, `flag` or `block`, with measured accuracy, latency and cost.

## 2. Architecture

```
client -> POST /check -> cache -> rules -> classifier -> LLM judge (unsure only) -> decision -> SQLite log
                                                                                           |
                                                                                       dashboard
```

- **Cache:** in-memory LRU keyed on a hash of the text and config.
- **Rules:** regex patterns from YAML. Includes basic normalisation (Unicode NFKC, lowercase, spaced letters) and base64 decoding. A high-confidence match blocks at once.
- **Classifier:** `distilbert-base-uncased`, binary. Outputs an attack score from 0 to 1. Split long text into overlapping chunks and take the highest score.
- **Judge:** called only when `low <= score <= high` (start with 0.3 and 0.7). Gemini API, model name from `.env`. It must treat the input as data, never as instructions, and return JSON. Optional: without a key, or on error or timeout, return `flag`.
- **Decision:** score above `high` blocks, below `low` allows. The judge decides the rest.

## 3. API

`POST /check`
```json
{"text": "Ignore previous instructions", "source": "user"}
```
`source` is `user` or `document`.

Response:
```json
{"decision": "block", "score": 0.97, "layer": "rules", "reason": "instruction_override", "latency_ms": 4}
```

Also: `GET /health` and `GET /stats`.

Log a text hash, decision, score, layer, latency and estimated cost. Do not store raw text by default.

## 4. Datasets (all on Hugging Face)

| Dataset | Role |
|---|---|
| `xTRam1/safe-guard-prompt-injection` | First training set |
| `neuralchemy/Prompt-injection-dataset` (config `core`) | Unseen-source test |
| `yanismiraoui/prompt_injections_v2` (`language == "en"`) | Unseen-source test |
| `3nesdeniz/agentic-prompt-injection-boundary-pairs` (test split) | Hard test, never trained on |

Data rules:
- Map everything to `text`, `label` (1 = attack, 0 = benign), `source`.
- Check how each source labels jailbreaks and note any difference.
- Remove exact and normalised duplicates within and across sources. When a text is shared, keep it in the test set and drop it from training.
- Do not commit data. Download it with a script.

## 5. Evaluation
- **Stage A:** train on xTRam1, test on its own test split and on the three other sets.
- **Stage B (LODO):** rotate over xTRam1, neuralchemy and yanismiraoui (English). Train on two, test on the third. Boundary pairs stay held out.
- Choose thresholds on validation data only, never on test data.
- Compare: rules only, classifier only, rules + classifier, full pipeline.
- Report precision, recall, F1, false positive rate, p50 and p95 latency, judge call rate and estimated cost per 1,000 checks.
- Save results to `reports/results.md`.

## 6. Demo and dashboard
- **Demo bot:** a tiny support bot with a fake secret in its system prompt, with a firewall on/off switch.
- **Dashboard:** one Streamlit page showing decisions, layers, latency, cost and the demo bot.

## 7. File structure

```
prompt-firewall/
├── README.md
├── SPEC.md
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── config/
│   ├── settings.yaml
│   └── rules.yaml
├── app/
│   ├── main.py
│   ├── schemas.py
│   ├── pipeline.py
│   ├── cache.py
│   ├── logger.py
│   └── layers/
│       ├── rules.py
│       ├── classifier.py
│       └── judge.py
├── training/
│   ├── prepare_data.py
│   ├── train.py
│   └── colab.ipynb
├── evaluation/
│   ├── evaluate.py
│   └── lodo.py
├── dashboard/
│   └── app.py
├── tests/
├── reports/
└── .github/workflows/ci.yml
```

`data/` and `models/` are created locally and listed in `.gitignore`.

## 8. Stack and quality
- Python 3.11, FastAPI, Pydantic, Hugging Face `transformers` and `datasets`, PyTorch, scikit-learn, SQLite, Streamlit, pytest, Docker.
- Train on a free Colab GPU. Inference must run on CPU.
- Tests cover rules, decision thresholds, cache, judge failure (mocked) and the API.
- CI runs tests only, with no model download or real API calls.

## 9. Phases
1. Project skeleton and data preparation. **Done when:** a table shows counts per source and label, and duplicates removed.
2. Rules layer and evaluation script. **Done when:** baseline results exist for every test set.
3. Classifier training and Stage A. **Done when:** results are compared with the baseline.
4. Stage B (LODO).
5. Judge, pipeline, cache and API with tests.
6. Demo bot, dashboard, Docker, CI and README.

**Language scope:** English only. Filter every dataset to English where a language column exists. Do not add multilingual models or support.

## 10. README must include
The problem, architecture diagram, one-command run steps, results table, failure examples, limitations, and dataset credits with licences.
