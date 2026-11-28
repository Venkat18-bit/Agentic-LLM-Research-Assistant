"""Prepare the persistent container cache at runtime, then start one API worker.

Never run this script during image builds. Local CLI/API entry points retain
their existing cache and loading behavior.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MODEL_IDS = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "sentence-transformers/all-MiniLM-L6-v2",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
)
CACHE_DIR = Path(__file__).resolve().parents[1] / "hf_cache"


def prepare_models(cache_dir: Path = CACHE_DIR) -> None:
    """Fetch only configuration/tokenizer files and safetensors into the volume."""
    from huggingface_hub import snapshot_download

    for model_id in MODEL_IDS:
        snapshot_download(
            repo_id=model_id,
            cache_dir=str(cache_dir),
            allow_patterns=[
                "*.json", "*.txt", "*.model", "*.tiktoken",
                "model.safetensors", "model-*.safetensors",
            ],
            ignore_patterns=["onnx/**", "openvino/**"],
        )


def main() -> None:
    """Fail before downloading if CUDA is unavailable; exec keeps signals intact."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Container CUDA is unavailable. Verify Docker Desktop WSL 2 GPU "
            "support and the NVIDIA driver before starting PDF QA."
        )
    if os.environ.get("PDF_QA_PREPARE_MODELS", "1") == "1":
        prepare_models()
    os.execvp(sys.executable, [
        sys.executable, "-m", "uvicorn",
        "agentic_llm_research_assistant.api.main:app",
        "--host", "0.0.0.0", "--port", "8000", "--workers", "1",
        "--no-access-log",
    ])


if __name__ == "__main__":
    main()
