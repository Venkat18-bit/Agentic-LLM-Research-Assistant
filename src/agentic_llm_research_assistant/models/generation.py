"""Shared local Qwen chat generation, with lazy ML imports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR: Path = Path(__file__).resolve().parents[3] / "hf_cache"


@dataclass(frozen=True)
class GenerationResult:
    """Decoded continuation and actual model placement."""

    text: str
    model_id: str
    device: str


def generate_chat(
    messages: list[dict[str, str]], *, max_new_tokens: int = 96,
    local_files_only: bool = False,
) -> GenerationResult:
    """Generate greedily with float16 safetensors on cuda:0.

    Cached-only loading is available for PDF QA. Imports and model loading occur
    only when called, so CLI help and offline orchestration tests need no GPU.
    """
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
    return GenerationResult(
        tokenizer.decode(continuation, skip_special_tokens=True),
        MODEL_ID, str(model.device),
    )
