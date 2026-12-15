"""Serial NF4 baseline-versus-adapter fixed-evidence comparison; metadata only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from agentic_llm_research_assistant.finetuning import experiment as ex, comparison
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--code-version")
    parser.add_argument("--image-id")
    parser.add_argument("--output")
    parser.add_argument("--confirm-exclusive-gpu", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=("baseline", "adapter"))
    parser.add_argument("--review-in-memory", action="store_true", help="One arm only, attached VS Code debugger; inspect Variables, never print outputs.")
    args = parser.parse_args()
    try:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
        if args.worker:
            payload = json.loads(sys.stdin.read(16384))
            with ex.quiet_libraries():
                result = comparison.worker(ex.Settings(**payload["settings"]), payload["arm"], Path(payload["adapter"]))
            print(json.dumps(result, allow_nan=False))
            return 0
        if not args.confirm_exclusive_gpu or args.adapter is None or not args.output:
            raise ValueError("Explicit GPU confirmation and artifact paths are required")
        settings = ex.Settings(args.revision, args.code_version, image_id=args.image_id)
        output = ex.fresh_path(args.output, "outputs")
        adapter = args.adapter.resolve()
        if not adapter.is_relative_to(ex.ROOT / "adapters") or not adapter.is_dir():
            raise ValueError("Use a local project adapter")
        ex.require_dependencies()
        if args.review_in_memory:
            if sys.gettrace() is None or args.arm is None:
                raise ValueError("Independent review needs one attached debugger arm")
            with ex.quiet_libraries():
                result = comparison.worker(settings, args.arm, adapter, human=True)
            state = comparison.acceptance(result)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                json.dump({**result, "acceptance": state, "metrics": comparison.summary(result["records"])}, stream, allow_nan=False, indent=2)
        else:
            if args.arm is not None:
                raise ValueError("Use separate processes for automated comparison")
            report = comparison.compare(Path(__file__).resolve(), settings, adapter, output)
            states = [arm.get("acceptance", "FAIL") for arm in report["reports"]]
            state = "FAIL" if "FAIL" in states else "PENDING" if "PENDING" in states else "PASS"
        print(json.dumps(dict(status="completed", category="adapter_evaluation_metadata_saved",
                              acceptance=state, improvement="NOT_ESTABLISHED")))
        return 1 if state == "FAIL" else 3 if state == "PENDING" else 0
    except Exception:
        print('{"status":"error","category":"adapter_evaluation_failed"}')
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
