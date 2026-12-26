# LLM Playground

Estimate tokens and cost for a prompt before you call an LLM across OpenAI, Google Gemini, and Anthropic models.

![FastAPI Swagger UI Demo](docs/fastapi.png)

![Streamlit UI Demo](docs/streamlit.png)

## What It Does

- **Token estimation:** Fast character-based heuristic (`~4 chars/token`) with an optional `--exact` / `"exact": true` mode using `tiktoken`.
- **Cost calculation:** Projects input, output, and total USD costs using `prices.json` (15 models: 5 each from OpenAI, Google Gemini, and Anthropic).
- **Cheapest model finder:** `cheapest_models()` ranks all supported models by total cost for your prompt.
- **Three interfaces, one core:** Use it via the **CLI** (`playground.py`), **FastAPI** (`app.py`), or **Streamlit UI** (`ui.py`).

## Project Structure

```text
LLM Playground/
├── README.md          # Project overview, setup, design choices, and next steps
├── requirements.txt   # Python dependencies (installed via uv)
├── prices.json        # Model -> provider & input/output price per 1M tokens (USD)
├── playground_core.py # Shared core: estimate_tokens, estimate_cost, list_models, cheapest_models
├── playground.py      # CLI entry point
├── app.py             # FastAPI service (POST /estimate, GET /models, GET /cheapest)
├── ui.py              # Streamlit web UI with model dropdown
├── docs/
│   ├── fastapi.png    # FastAPI Swagger UI screenshot
│   └── streamlit.png  # Streamlit web UI screenshot
└── tests/
    ├── test_core.py   # Pytest unit tests for playground_core.py
    └── test_api.py    # FastAPI TestClient endpoint tests
```

## Run It

### 1. Install `uv` & Set Up Virtual Environment

**Install `uv` (Windows PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Create and activate `.venv` inside `LLM Playground`:**

```powershell
cd "LLM Playground"
uv venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, then activate again.

**Install dependencies from `requirements.txt`:**

```powershell
uv pip install -r requirements.txt
```

### 2. Run the CLI

```bash
# List all 15 supported models and their pricing
python playground.py --list-models

# Estimate tokens and cost
python playground.py "Summarise this text" --model gpt-4o-mini --out 300

# Use --exact for exact tokenization via tiktoken
python playground.py "Summarise this text" --model gpt-4o-mini --out 300 --exact
```

### 3. Run the FastAPI Server

```bash
uvicorn app:app --reload      # Interactive API docs at http://127.0.0.1:8000/docs
```

Available endpoints:
- `GET /models` — List all supported models and pricing.
- `POST /estimate` — Estimate tokens and cost for `{ "text", "model", "expected_output_tokens", "exact" }`.
- `GET /cheapest` — Find the top N cheapest models for a prompt.

### 4. Run the Streamlit UI

```bash
streamlit run ui.py
```

### 5. Run Tests

```bash
pytest -v
```

## Design Choices

- **Prices live in `prices.json`** so model rates can be updated without changing Python code.
- **CLI, FastAPI, and Streamlit UI share one core (`playground_core.py`)**, keeping token estimation and cost math consistent everywhere.
- **Beginner-friendly, documented code** with `uv` + `requirements.txt` for fast, reproducible environments.

## Next Steps

- Streaming cost estimation and live API execution to compare estimated vs. actual tokens
- Side-by-side model comparison view in the CLI and Streamlit UI
- Additional providers and cached-token pricing support
