"""Serial, offline-only Qwen precision benchmark. --help never imports torch."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precisions", nargs="+", choices=("fp16", "int8", "nf4"),
                        default=["fp16", "int8", "nf4"])
    parser.add_argument("--revision", help="Required cached immutable model commit hash.")
    parser.add_argument("--prompt-file", type=Path, help="Optional UTF-8 input; never included in metrics.")
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worker-timeout", type=float, default=600.0,
                        help="Maximum seconds per precision worker, including loading (default: 600).")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable content-free stderr progress; stdout remains final JSON only.")
    parser.add_argument("--confirm-exclusive-gpu", action="store_true",
                        help="Confirm all other GPU-loaded Qwen processes have been stopped.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    from agentic_llm_research_assistant.evaluation.inference_benchmark import (
        BenchmarkSettings, WorkerInput, run_serial_workers, worker_result,
    )

    if args.worker:
        try:
            request = WorkerInput.model_validate_json(sys.stdin.read(1024 * 1024))
        except Exception:
            # No untrusted validation messages or request content are emitted.
            return 2
        print(worker_result(request).model_dump_json())
        return 0
    if not args.confirm_exclusive_gpu:
        parser.error("GPU exclusivity must be confirmed before running workers.")
    try:
        if not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0:
            raise ValueError("Invalid timeout")
        settings = [BenchmarkSettings(
            precision=value, revision=args.revision, warmup_runs=args.warmup_runs,
            runs=args.runs, max_new_tokens=args.max_new_tokens, seed=args.seed,
        ) for value in dict.fromkeys(args.precisions)]
        prompt = "Explain why unit tests help detect software regressions."
        if args.prompt_file is not None:
            if args.prompt_file.stat().st_size > 256 * 1024:
                raise ValueError("Input too large")
            prompt = args.prompt_file.read_text(encoding="utf-8-sig")
        if not prompt.strip() or len(prompt) > 65536:
            raise ValueError("Invalid input")
    except Exception:
        print(json.dumps({"status": "error", "error_code": "invalid_input"}))
        return 2
    results = run_serial_workers(Path(__file__).resolve(), settings, prompt,
                                 worker_timeout=args.worker_timeout, progress=not args.no_progress)
    print(json.dumps([result.model_dump(mode="json") for result in results], allow_nan=False))
    return 0 if all(result.status == "ok" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
