"""Web UI for LLM Playground built with Streamlit."""

# Third-party library for building interactive Python web apps:
import streamlit as st  # Provides UI widgets like dropdowns, text areas, and metric cards.

# Import our core functions from playground_core.py:
from playground_core import estimate_cost, estimate_tokens, list_models


# Configure the browser tab title and page layout.
st.set_page_config(page_title="LLM Playground", layout="centered")

st.title("LLM Playground")
st.write("Estimate token counts and API costs before sending your prompt.")

# Load all available models from prices.json using our core helper.
models = list_models()

# Build a mapping from a readable dropdown label to the actual model ID.
# Example: "gpt-4o-mini (OpenAI — $0.15 / $0.60 per 1M)" -> "gpt-4o-mini"
model_options = {}
for entry in models:
    label = (
        f"{entry['model']} "
        f"({entry['provider']} — ${entry['input_per_1m']:.2f} in / ${entry['output_per_1m']:.2f} out)"
    )
    model_options[label] = entry["model"]

# --- UI Form ---
selected_label = st.selectbox("Select a Model", options=list(model_options.keys()))
selected_model = model_options[selected_label]

prompt = st.text_area(
    "Enter your prompt",
    value="Explain attention mechanisms in transformers simply.",
    height=150,
)

# Place output tokens and exact-mode toggle side by side in two columns.
col1, col2 = st.columns(2)
with col1:
    output_tokens = st.number_input("Expected output tokens", min_value=0, value=500, step=50)
with col2:
    st.write("")  # Vertical spacing so the checkbox aligns nicely with the number input.
    use_exact = st.checkbox("Use exact tokenizer (tiktoken)", value=False)

# --- Calculation & Results ---
if prompt.strip():
    input_tokens = estimate_tokens(prompt, exact=use_exact, model=selected_model)
    result = estimate_cost(
        model=selected_model,
        input_tokens=input_tokens,
        output_tokens=int(output_tokens),
    )

    st.subheader("Cost Estimate")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Input Tokens", f"{result['input_tokens']}")
    m2.metric("Input Cost", f"${result['input_cost']:.6f}")
    m3.metric("Output Cost", f"${result['output_cost']:.6f}")
    m4.metric("Total Cost", f"${result['total_cost']:.6f}")
else:
    st.info("Enter a prompt above to see the token and cost estimate.")
