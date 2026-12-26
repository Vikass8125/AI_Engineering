"""Unit tests for playground_core.py using pytest."""

# Built-in Python libraries:
import sys              # Used to add the parent folder to Python's module search path.
from pathlib import Path  # Used to locate the project root folder cleanly.

# Third-party testing library:
import pytest           # Used for pytest.approx() (floating-point comparison) and pytest.raises() (error checks).

# Add the parent directory ("LLM Playground/") to sys.path so pytest can import playground_core.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from playground_core import cheapest_models, estimate_cost, estimate_tokens, list_models, load_prices


def test_load_prices_contains_15_models():
    """Verify prices.json loads properly and contains 5 models per provider (15 total)."""
    prices = load_prices()

    assert len(prices) == 15
    assert "gpt-4o-mini" in prices
    assert "gemini-3.5-flash-lite" in prices
    assert "claude-haiku-5-5" in prices


def test_list_models_structure():
    """Verify list_models() returns clean records with provider and pricing keys."""
    models = list_models()

    assert len(models) == 15

    # Check that every model entry has all expected fields.
    for entry in models:
        assert "model" in entry
        assert "provider" in entry
        assert "input_per_1m" in entry
        assert "output_per_1m" in entry


def test_estimate_tokens_empty_string():
    """An empty prompt should always return 0 tokens in both modes."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("", exact=True) == 0


def test_estimate_tokens_heuristic():
    """Heuristic mode estimates ~4 characters per token, rounded up."""
    # 12 characters -> 12 / 4 = 3 tokens
    assert estimate_tokens("Hello world!") == 3

    # 5 characters -> ceil(5 / 4) = 2 tokens
    assert estimate_tokens("Hello") == 2


def test_estimate_tokens_exact_tiktoken():
    """Exact mode uses tiktoken and works for OpenAI and non-OpenAI fallback models."""
    prompt = "Explain attention mechanisms in transformers simply."

    openai_tokens = estimate_tokens(prompt, exact=True, model="gpt-4o-mini")
    fallback_tokens = estimate_tokens(prompt, exact=True, model="claude-sonnet-5-6")

    assert isinstance(openai_tokens, int)
    assert openai_tokens > 0
    assert isinstance(fallback_tokens, int)
    assert fallback_tokens > 0


def test_estimate_cost_calculation():
    """Verify input, output, and total cost math for a known model."""
    # gpt-4o-mini: $0.15 per 1M input tokens, $0.60 per 1M output tokens
    result = estimate_cost(model="gpt-4o-mini", input_tokens=1_000_000, output_tokens=500_000)

    assert result["model"] == "gpt-4o-mini"
    assert result["provider"] == "OpenAI"
    assert result["input_cost"] == pytest.approx(0.15)
    assert result["output_cost"] == pytest.approx(0.30)
    assert result["total_cost"] == pytest.approx(0.45)


def test_estimate_cost_unknown_model_raises_error():
    """Requesting an unknown model should raise a clear ValueError."""
    with pytest.raises(ValueError, match="Unknown model"):
        estimate_cost(model="non-existent-model", input_tokens=100, output_tokens=100)


def test_estimate_cost_negative_tokens_raises_error():
    """Negative token counts are invalid and should raise a ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        estimate_cost(model="gpt-4o-mini", input_tokens=-10, output_tokens=100)


def test_cheapest_models_returns_sorted_top_n():
    """Verify cheapest_models() returns top N models sorted from lowest to highest cost."""
    top_3 = cheapest_models("Explain transformers simply.", output_tokens=500, top_n=3)

    assert len(top_3) == 3
    # claude-haiku-5-5 ($0.10 in / $0.50 out) is the cheapest model in prices.json.
    assert top_3[0]["model"] == "claude-haiku-5-5"
    assert top_3[0]["total_cost"] <= top_3[1]["total_cost"] <= top_3[2]["total_cost"]


def test_cheapest_models_invalid_top_n_raises_error():
    """Requesting fewer than 1 model should raise a ValueError."""
    with pytest.raises(ValueError, match="at least 1"):
        cheapest_models("Hello", output_tokens=100, top_n=0)
