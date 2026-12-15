"""Shared local Qwen chat generation, with lazy ML imports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_llm_research_assistant.models.precision import (
    Precision, process_configuration, require_quantization_dependencies,
)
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
    config = process_configuration()
    if config.precision != Precision.FP16:
        require_quantization_dependencies()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; a CUDA-enabled GPU is required.")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision_args = {"revision": config.revision} if config.revision else {}
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, cache_dir=str(CACHE_DIR), trust_remote_code=False,
        local_files_only=local_files_only,
        **revision_args,
    )
    model_args = dict(
        cache_dir=str(CACHE_DIR), use_safetensors=True,
        dtype=torch.float16, trust_remote_code=False,
        local_files_only=local_files_only,
        **revision_args,
    )
    if config.precision != Precision.FP16:
        from transformers import BitsAndBytesConfig

        quantization = (BitsAndBytesConfig(load_in_8bit=True)
                        if config.precision == Precision.INT8 else BitsAndBytesConfig(
                            load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.float16,
                            bnb_4bit_use_double_quant=False,
                        ))
        model_args.update(quantization_config=quantization, device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_args)
    if config.precision == Precision.FP16:
        model = model.to(torch.device("cuda:0"))
    else:
        placements = getattr(model, "hf_device_map", {})
        if (str(model.device) != "cuda:0" or
                any(str(device) not in {"0", "cuda:0"} for device in placements.values())):
            raise RuntimeError("Quantized Qwen must reside entirely on CUDA device 0.")
    model.eval()
    return tokenizer, model


def load_qwen(
    *, local_files_only: bool = False, precision: str | Precision | None = None,
    revision: str | None = None,
) -> tuple[Any, Any]:
    """Select process precision once and guard cached bundles against mismatches."""
    config = process_configuration(precision, revision)
    return get_model("qwen", lambda: _load_qwen(local_files_only), configuration=config)


def generate_chat(
    messages: list[dict[str, str]], *, max_new_tokens: int = 96,
    local_files_only: bool = False,
    allowed_responses: tuple[str, ...] | None = None,
    precision: str | Precision | None = None,
    revision: str | None = None,
) -> GenerationResult:
    """Generate greedily, reusing the API's model bundle when its cache is active."""
    import torch

    tokenizer, model = load_qwen(
        local_files_only=local_files_only, precision=precision, revision=revision,
    )
    with span("qwen_generation"):
        chat = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False).to(model.device)
        constraints = {}
        if allowed_responses is not None:
            if not allowed_responses or any(not value for value in allowed_responses):
                raise ValueError("Allowed responses must be nonempty labels")
            sequences = [tokenizer.encode(value, add_special_tokens=False)
                         for value in allowed_responses]
            prompt_length = inputs["input_ids"].shape[1]

            def allowed_tokens(batch_id, token_ids):
                prefix = token_ids[prompt_length:].tolist()
                return next_label_tokens(sequences, prefix, tokenizer.eos_token_id)

            constraints["prefix_allowed_tokens_fn"] = allowed_tokens
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
                **constraints,
            )
        continuation = output[0, inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(continuation, skip_special_tokens=True)
    return GenerationResult(text, MODEL_ID, str(model.device))


def next_label_tokens(sequences: list[list[int]], prefix: list[int], eos: int) -> list[int]:
    """Constrain label decoding without selecting any particular label."""
    choices = set()
    for sequence in sequences:
        if sequence[:len(prefix)] == prefix:
            choices.add(sequence[len(prefix)] if len(sequence) > len(prefix) else eos)
    if not choices:
        raise ValueError("Generated label prefix is outside the allowed responses")
    return sorted(choices)
