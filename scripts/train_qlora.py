"""Offline validation or explicit, local-checkpoint-only Task 19 QLoRA training."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from agentic_llm_research_assistant.finetuning import experiment as ex
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--check-dependencies", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--code-version")
    parser.add_argument("--image-id", help="Optional immutable experiment-image identity.")
    parser.add_argument("--output")
    parser.add_argument("--confirm-exclusive-gpu", action="store_true")
    args = parser.parse_args()
    stream = sys.stdout
    last_stage = "configuration"
    def progress(event):
        nonlocal last_stage
        last_stage = event["stage"]
        stream.write(json.dumps(dict(category="qlora_training_progress", **event), allow_nan=False) + "\n")
        stream.flush()
    try:
        if args.validate:
            splits = ex.load_splits()
            print(json.dumps({"status": "ok", "counts": {k: len(v) for k, v in splits.items()},
                              "dataset_sha256": ex.dataset_hash()}))
            return 0
        if args.check_dependencies:
            report = ex.dependencies()
            print(json.dumps(report))
            return 0 if report["compatible_pins"] else 1
        if not args.confirm_exclusive_gpu or not args.output:
            raise ValueError("Explicit GPU confirmation and fresh output are required")
        settings = ex.Settings(args.revision, args.code_version, image_id=args.image_id)
        output = ex.fresh_path(args.output, "adapters")
        ex.require_dependencies()
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
        with ex.quiet_libraries():
            ex.train(settings, output, progress=progress)
        print('{"status":"ok","category":"adapter_saved"}')
        return 0
    except Exception as exc:
        known = {"Nonfinite training loss", "Nonfinite validation loss", "Nonfinite adapter gradients",
                 "Nonfinite adapter parameters", "Unexpected base gradients", "Missing adapter gradients",
                 "Experiment inputs changed", "Optimizer step count mismatch"}
        blocker = str(exc) if str(exc) in known else type(exc).__name__
        print(json.dumps(dict(status="error", category="qlora_training_failed", stage=last_stage, blocker=blocker)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
