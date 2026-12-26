"""FastAPI web service for LLM Playground."""

# Third-party libraries:
from fastapi import FastAPI, HTTPException, Query  # FastAPI framework, HTTP errors, and query validation.
from pydantic import BaseModel, Field              # Pydantic models for request body validation.

# Import shared core logic so the CLI, UI, and API all stay consistent.
from playground_core import cheapest_models, estimate_cost, estimate_tokens, list_models, load_prices

# Create the FastAPI application (Swagger UI docs are automatically available at /docs).
app = FastAPI(
    title="LLM Playground",
    description="Estimate prompt token counts and API costs across OpenAI, Gemini, and Anthropic models.",
)

# Load model prices once when the server starts.
PRICES = load_prices()


class EstimateIn(BaseModel):
    """Request body schema for POST /estimate."""

    text: str = Field(..., description="The prompt text to measure.")
    model: str = Field(..., description="Model ID from prices.json (e.g. gpt-4o-mini).")
    expected_output_tokens: int = Field(
        500,
        ge=0,
        description="Expected number of output tokens (must be 0 or greater).",
    )
    exact: bool = Field(
        False,
        description="If true, use tiktoken for exact token counting.",
    )


@app.post("/estimate")
def estimate(body: EstimateIn):
    """Estimate input tokens and projected USD cost for a prompt and model."""
    if body.model not in PRICES:
        raise HTTPException(status_code=404, detail=f"Unknown model: {body.model}")

    input_tokens = estimate_tokens(body.text, exact=body.exact, model=body.model)
    return estimate_cost(
        model=body.model,
        input_tokens=input_tokens,
        output_tokens=body.expected_output_tokens,
        prices=PRICES,
    )


@app.get("/models")
def models():
    """Return all supported models and their per-1M token pricing."""
    return list_models(PRICES)


@app.get("/cheapest")
def cheapest(
    text: str = Query(..., description="The prompt text to measure."),
    expected_output_tokens: int = Query(500, ge=0, description="Expected output tokens."),
    top_n: int = Query(3, ge=1, description="Number of cheapest models to return."),
    exact: bool = Query(False, description="Use tiktoken for exact token counting."),
):
    """Return the top N cheapest models for a given prompt and output token count."""
    return cheapest_models(
        text=text,
        output_tokens=expected_output_tokens,
        top_n=top_n,
        exact=exact,
        prices=PRICES,
    )
