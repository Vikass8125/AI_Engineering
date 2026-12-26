"""CLI entry point for LLM Playground."""

# Built-in Python libraries:
import argparse  # Used to parse command-line arguments like --model, --out, and --exact.
import sys       # Used to exit with a non-zero status code when an error occurs.

# Import our core functions from playground_core.py.
from playground_core import estimate_cost, estimate_tokens, list_models


def print_models_table() -> None:
    """Print all available models and their per-1M token prices in a readable table."""
    models = list_models()

    print("\nAvailable Models (prices in USD per 1M tokens):")
    print("-" * 70)
    print(f"{'Model':<26} {'Provider':<16} {'Input / 1M':>12} {'Output / 1M':>12}")
    print("-" * 70)

    for entry in models:
        model_name = entry["model"]
        provider = entry["provider"]
        input_price = f"${entry['input_per_1m']:.2f}"
        output_price = f"${entry['output_per_1m']:.2f}"
        print(f"{model_name:<26} {provider:<16} {input_price:>12} {output_price:>12}")

    print("-" * 70)
    print(f"Total: {len(models)} models\n")


def build_parser() -> argparse.ArgumentParser:
    """Create and configure the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Estimate LLM token counts and API costs before sending a prompt."
    )

    # Positional argument for the prompt text. nargs="?" makes it optional
    # so users can run `python playground.py --list-models` without a prompt.
    parser.add_argument(
        "prompt",
        nargs="?",
        help="The prompt text to estimate tokens and cost for.",
    )

    parser.add_argument(
        "--model",
        type=str,
        help="Model name from prices.json (e.g. gpt-4o-mini, gemini-helium, claude-sonnet-5-6).",
    )

    parser.add_argument(
        "--out",
        type=int,
        default=500,
        help="Expected number of output tokens (default: 500).",
    )

    parser.add_argument(
        "--exact",
        action="store_true",
        help="Use tiktoken for exact token counting instead of the character heuristic.",
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all supported models and their pricing from prices.json, then exit.",
    )

    return parser


def main() -> None:
    """Main entry point for the CLI."""
    parser = build_parser()
    args = parser.parse_args()

    # If --list-models is passed, show the table and exit immediately.
    if args.list_models:
        print_models_table()
        return

    # Otherwise, both a prompt and --model are required.
    if not args.prompt:
        parser.error("Please provide a prompt, or use --list-models to view available models.")
    if not args.model:
        parser.error("Please provide --model <MODEL_NAME>, or use --list-models to view options.")

    try:
        # Step 1: Count or estimate input tokens.
        input_tokens = estimate_tokens(args.prompt, exact=args.exact, model=args.model)

        # Step 2: Calculate projected costs using prices.json.
        result = estimate_cost(
            model=args.model,
            input_tokens=input_tokens,
            output_tokens=args.out,
        )
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    # Step 3: Display the formatted cost breakdown.
    token_label = f"{input_tokens} (exact)" if args.exact else f"~{input_tokens} (estimated)"

    print(f"Model:         {result['model']} ({result['provider']})")
    print(f"Input tokens:  {token_label}")
    print(f"Output tokens: {result['output_tokens']}")
    print(f"Input cost:    ${result['input_cost']:.6f}")
    print(f"Output cost:   ${result['output_cost']:.6f}")
    print(f"Total cost:    ${result['total_cost']:.6f}")


if __name__ == "__main__":
    main()
