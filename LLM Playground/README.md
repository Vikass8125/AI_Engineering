# LLM Playground

A lightweight Python CLI (and upcoming web UI) tool to estimate token counts and API costs for LLM prompts across OpenAI, Google Gemini, and Anthropic models before sending them to a provider.

## What It Does

- Estimates input token counts from a prompt (with an optional `--exact` mode using `tiktoken`).
- Calculates projected input and output costs in USD using real model pricing from `prices.json` (5 models each from OpenAI, Google Gemini, and Anthropic).
- Lists all supported models and their per-1M token pricing directly from the CLI (`--list-models`), with a model selector dropdown planned for the UI.

## Project Structure

```text
LLM Playground/
├── README.md          # Project overview, setup, demo, and usage instructions
├── requirements.txt   # Python dependencies (installed via uv)
├── prices.json        # Model -> provider & input/output price per 1M tokens (USD)
├── playground_core.py # Token and cost estimation logic (estimate_tokens, estimate_cost)
├── playground.py      # CLI entry point
├── app.py             # Streamlit web UI with model dropdown
└── tests/
    └── test_core.py   # Pytest unit tests
```

## Demo

List all available models:

```bash
python playground.py --list-models
```

Estimate cost for a prompt:

```bash
python playground.py "Explain attention mechanisms in transformers simply." --model gpt-4o-mini --out 500
```

Example output:

```text
Model:         gpt-4o-mini (OpenAI)
Input tokens:  ~9 (estimated)
Output tokens: 500
Input cost:    $0.000001
Output cost:   $0.000300
Total cost:    $0.000301
```

## How to Run

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (fast Python package and environment manager)

### 1. Install `uv`

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Create and Activate the Virtual Environment

Navigate into the `LLM Playground` folder and create `.venv`:

```powershell
cd "LLM Playground"
uv venv
```

**Activate on Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, then activate again.

**Activate on macOS / Linux:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies from `requirements.txt`

Instead of installing packages one by one, install everything listed in `requirements.txt` with `uv`:

```powershell
uv pip install -r requirements.txt
```

### 4. Usage

```bash
# List all supported models from prices.json
python playground.py --list-models

# Estimate tokens and cost
python playground.py "your prompt" --model <MODEL_NAME> --out <OUTPUT_TOKENS>

# Use --exact for exact tokenization via tiktoken
python playground.py "your prompt" --model <MODEL_NAME> --out <OUTPUT_TOKENS> --exact

# Launch the Streamlit web UI (with model dropdown)
streamlit run app.py
```

### 5. Running Tests

```bash
pytest
```
