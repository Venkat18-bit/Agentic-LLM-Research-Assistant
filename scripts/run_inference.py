"""Run a single Qwen chat prompt on CUDA; first use downloads model artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR: Path = Path(__file__).resolve().parents[1] / "hf_cache"


def main() -> int:
    """Parse a question, generate greedily on cuda:0, and print its continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, help="Question to ask the model.")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("--prompt must contain non-whitespace text")

    # Keep --help usable without importing optional ML dependencies.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        from agentic_llm_research_assistant.models.generation import generate_chat

        result = generate_chat([{"role": "user", "content": args.prompt}])
        print(f"Model ID: {result.model_id}")
        print(f"Device: {result.device}")
        print(result.text)
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
