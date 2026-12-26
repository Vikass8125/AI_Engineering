"""API endpoint tests for app.py using FastAPI's TestClient."""

# Built-in Python libraries:
import sys              # Used to add the project root to Python's import search path.
from pathlib import Path  # Used to locate the project root folder cleanly.

# Third-party testing libraries:
from fastapi.testclient import TestClient  # Simulates HTTP requests against FastAPI without starting uvicorn.

# Add the parent directory ("LLM Playground/") to sys.path so we can import app.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app

# Create a reusable test client wrapped around our FastAPI app.
client = TestClient(app)


def test_get_models_returns_all_models():
    """GET /models should return HTTP 200 and all 15 models from prices.json."""
    response = client.get("/models")

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 15
    assert "model" in data[0]
    assert "provider" in data[0]


def test_post_estimate_success():
    """POST /estimate should return HTTP 200 and accurate cost fields."""
    payload = {
        "text": "Explain attention mechanisms in transformers simply.",
        "model": "gpt-4o-mini",
        "expected_output_tokens": 500,
        "exact": False,
    }
    response = client.post("/estimate", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "gpt-4o-mini"
    assert data["provider"] == "OpenAI"
    assert data["input_tokens"] > 0
    assert data["output_tokens"] == 500
    assert data["total_cost"] == data["input_cost"] + data["output_cost"]


def test_post_estimate_exact_mode():
    """POST /estimate with exact=True should use tiktoken and return HTTP 200."""
    payload = {
        "text": "Hello world!",
        "model": "gpt-4o-mini",
        "expected_output_tokens": 100,
        "exact": True,
    }
    response = client.post("/estimate", json=payload)

    assert response.status_code == 200
    assert response.json()["input_tokens"] > 0


def test_post_estimate_unknown_model_returns_404():
    """POST /estimate with an unknown model should return HTTP 404."""
    payload = {
        "text": "Hello",
        "model": "non-existent-model",
        "expected_output_tokens": 100,
    }
    response = client.post("/estimate", json=payload)

    assert response.status_code == 404
    assert "Unknown model" in response.json()["detail"]


def test_post_estimate_negative_output_tokens_returns_422():
    """Pydantic should reject negative expected_output_tokens with HTTP 422."""
    payload = {
        "text": "Hello",
        "model": "gpt-4o-mini",
        "expected_output_tokens": -5,
    }
    response = client.post("/estimate", json=payload)

    assert response.status_code == 422


def test_get_cheapest_returns_sorted_models():
    """GET /cheapest should return HTTP 200 and the top N cheapest models."""
    response = client.get(
        "/cheapest",
        params={"text": "Explain transformers simply.", "expected_output_tokens": 500, "top_n": 3},
    )

    assert response.status_code == 200
    data = response.json()
    assert len(data) == 3
    assert data[0]["model"] == "claude-haiku-5-5"
    assert data[0]["total_cost"] <= data[1]["total_cost"] <= data[2]["total_cost"]
