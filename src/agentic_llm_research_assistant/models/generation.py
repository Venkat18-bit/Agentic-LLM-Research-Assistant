"""Shared local Qwen chat generation, with lazy ML imports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_llm_research_assistant.models.runtime import get_model
from agentic_llm_research_assistant.models.timing import span

MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR: Path = Path(__file__).resolve().parents[3] / "hf_cache"


@dataclass(frozen=True)
class GenerationResult:
    """Decoded continuation and actual model placement."""

    text: str
    model_id: str
    device: str


def _load_qwen(local_files_only: bool) -> tuple[Any, Any]:
    """Load the tokenizer and CUDA model as one reusable bundle."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; a CUDA-enabled GPU is required.")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, cache_dir=str(CACHE_DIR), trust_remote_code=False,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, cache_dir=str(CACHE_DIR), use_safetensors=True,
        dtype=torch.float16, trust_remote_code=False,
        local_files_only=local_files_only,
    ).to(torch.device("cuda:0"))
    model.eval()
    return tokenizer, model


def generate_chat(
    messages: list[dict[str, str]], *, max_new_tokens: int = 96,
    local_files_only: bool = False,
) -> GenerationResult:
    """Generate greedily, reusing the API's model bundle when its cache is active."""
    import torch

    tokenizer, model = get_model("qwen", lambda: _load_qwen(local_files_only))
    with span("qwen_generation"):
        chat = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
            )
        continuation = output[0, inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(continuation, skip_special_tokens=True)
    return GenerationResult(text, MODEL_ID, str(model.device))
