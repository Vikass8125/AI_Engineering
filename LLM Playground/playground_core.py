"""Core token and cost estimation logic for LLM Playground."""

# Built-in Python libraries:
import json   # Used to read and parse the prices.json file into a Python dictionary.
import math   # Used for math.ceil() to round token estimates up to a whole number.
from pathlib import Path  # Used to build file paths that work on Windows, macOS, and Linux.
from typing import Any    # Used in type hints when a dictionary holds mixed value types.

# Path to prices.json in the same folder as this script.
DEFAULT_PRICES_PATH = Path(__file__).resolve().parent / "prices.json"


def load_prices(prices_path: Path | str = DEFAULT_PRICES_PATH) -> dict[str, dict[str, Any]]:
    """Load model pricing data from a JSON file.

    Args:
        prices_path: Path to the JSON file containing model prices.

    Returns:
        A dictionary where each key is a model name (e.g. "gpt-4o-mini")
        and each value is a dictionary with provider, input_per_1m, and output_per_1m.
    """
    path = Path(prices_path)

    # Open the file safely using UTF-8 encoding and convert JSON text into a Python dict.
    with path.open("r", encoding="utf-8") as file:
        prices = json.load(file)

    return prices


def list_models(prices: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Return a list of all available models and their pricing details.

    Args:
        prices: Optional pre-loaded prices dictionary. If None, loads from prices.json.

    Returns:
        A list of dictionaries. Each dictionary represents one model with keys:
        'model', 'provider', 'input_per_1m', and 'output_per_1m'.
    """
    if prices is None:
        price_table = load_prices()
    else:
        price_table = prices

    models = []

    # Loop through each model entry in the dictionary and build a clean record for it.
    for model_name, info in price_table.items():
        model_entry = {
            "model": model_name,
            "provider": info.get("provider", "Unknown"),
            "input_per_1m": info["input_per_1m"],
            "output_per_1m": info["output_per_1m"],
        }
        models.append(model_entry)

    return models


def estimate_tokens(text: str, exact: bool = False, model: str | None = None) -> int:
    """Estimate or count the number of tokens in a text string.

    Args:
        text: The input prompt text to measure.
        exact: If False, uses a fast character-based estimate (~4 chars per token).
               If True, uses the `tiktoken` library for exact tokenization.
        model: Optional model name so `tiktoken` can pick the matching tokenizer.

    Returns:
        The estimated or exact number of tokens as an integer.

    Raises:
        RuntimeError: If `exact=True` but `tiktoken` is not installed.
    """
    # An empty string always has 0 tokens.
    if not text:
        return 0

    if exact:
        # Import tiktoken only when --exact is requested.
        try:
            import tiktoken  # OpenAI's fast BPE tokenizer library.
        except ImportError as error:
            raise RuntimeError(
                "tiktoken is required for --exact mode. "
                "Install it with: uv pip install -r requirements.txt"
            ) from error

        # Try to get the exact tokenizer for the model; fall back to 'o200k_base'
        # for newer models or non-OpenAI models (like Gemini or Claude).
        if model:
            try:
                encoding = tiktoken.encoding_for_model(model)
            except KeyError:
                encoding = tiktoken.get_encoding("o200k_base")
        else:
            encoding = tiktoken.get_encoding("o200k_base")

        tokens = encoding.encode(text)
        return len(tokens)

    # Heuristic mode: roughly 4 characters equals 1 token in English text.
    # math.ceil rounds up, and max(1, ...) ensures non-empty text is at least 1 token.
    estimated = math.ceil(len(text) / 4)
    return max(1, estimated)


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    prices: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Calculate projected input, output, and total API cost in USD.

    Args:
        model: Name of the model (must exist in prices.json).
        input_tokens: Number of tokens in the input prompt.
        output_tokens: Expected number of tokens in the model's response.
        prices: Optional pre-loaded prices dictionary. If None, loads from prices.json.

    Returns:
        A dictionary containing the model name, provider, token counts,
        input_cost, output_cost, and total_cost (in USD).

    Raises:
        ValueError: If token counts are negative or the model is not found.
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")

    if prices is None:
        price_table = load_prices()
    else:
        price_table = prices

    if model not in price_table:
        available_models = ", ".join(price_table.keys())
        raise ValueError(f"Unknown model '{model}'. Available models: {available_models}")

    model_info = price_table[model]

    # Prices in prices.json are per 1,000,000 tokens, so divide token counts by 1,000,000.
    input_cost = (input_tokens / 1_000_000) * model_info["input_per_1m"]
    output_cost = (output_tokens / 1_000_000) * model_info["output_per_1m"]
    total_cost = input_cost + output_cost

    result = {
        "model": model,
        "provider": model_info.get("provider", "Unknown"),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost,
    }
    return result


def _get_total_cost(estimate: dict[str, Any]) -> float:
    """Helper function used by cheapest_models() to sort estimates by total_cost."""
    return estimate["total_cost"]


def cheapest_models(
    text: str,
    output_tokens: int = 500,
    top_n: int = 3,
    exact: bool = False,
    prices: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Find the most affordable models for a given prompt and output token count.

    Args:
        text: The input prompt text.
        output_tokens: Expected number of output tokens (default: 500).
        top_n: How many of the cheapest models to return (default: 3).
        exact: Whether to use tiktoken for exact input token counting.
        prices: Optional pre-loaded prices dictionary. If None, loads from prices.json.

    Returns:
        A list of cost-estimate dictionaries sorted from lowest to highest total_cost,
        containing at most `top_n` items.

    Raises:
        ValueError: If `top_n` is less than 1 or `output_tokens` is negative.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if prices is None:
        price_table = load_prices()
    else:
        price_table = prices

    # Estimate input tokens once for the prompt.
    input_tokens = estimate_tokens(text, exact=exact)

    all_estimates = []
    # Calculate the cost for every model in prices.json.
    for model_name in price_table:
        cost_info = estimate_cost(
            model=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            prices=price_table,
        )
        all_estimates.append(cost_info)

    # Sort from cheapest (lowest total_cost) to most expensive.
    all_estimates.sort(key=_get_total_cost)

    # Return only the top N cheapest models.
    return all_estimates[:top_n]
