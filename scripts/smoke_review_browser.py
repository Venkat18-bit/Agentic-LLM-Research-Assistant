"""Model-free synthetic browser connectivity checks; emits fixed diagnostics only."""

from __future__ import annotations

import argparse
import builtins
import json
import os
import sys
import threading
from time import monotonic
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
BLOCKED = {"torch", "torchvision", "torchaudio", "transformers", "sentence_transformers", "bitsandbytes", "accelerate"}


class ModelImportBlocked(Exception):
    pass


class InvalidInput(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise InvalidInput()


def main() -> int:
    output = sys.stdout
    def emit(status, category):
        output.write(json.dumps({"status": status, "category": category}) + "\n")
        output.flush()
    timer = None
    original_import = builtins.__import__
    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in BLOCKED:
            raise ModelImportBlocked()
        return original_import(name, *args, **kwargs)
    try:
        parser = Parser(description=__doc__)
        parser.add_argument("mode", choices=("serve", "probe", "check-config", "check-publication"))
        parser.add_argument("--port", type=int, default=8765)
        parser.add_argument("--container-bind", action="store_true")
        parser.add_argument("--deadline", type=int, help="Finite seconds; defaults: serve 300, probe 60, config 15.")
        args = parser.parse_args()
        deadline = args.deadline if args.deadline is not None else {"serve": 300, "probe": 60, "check-config": 15, "check-publication": 15}[args.mode]
        if args.port != 8765 or not 1 <= deadline <= 600 or (args.container_bind and args.mode != "serve"):
            raise InvalidInput()
        if any(name.split(".")[0] in BLOCKED for name in sys.modules):
            raise ModelImportBlocked()
        builtins.__import__ = guarded_import
        started = monotonic()
        def hard_stop():
            emit("error", "review_browser_deadline")
            os._exit(1)
        timer = threading.Timer(deadline + 10, hard_stop)
        timer.daemon = True
        timer.start()
        from agentic_llm_research_assistant.evaluation import browser_smoke as smoke
        from agentic_llm_research_assistant.evaluation.human_review import ReviewStartupError
        try:
            if args.mode in {"check-config", "check-publication"}:
                with smoke.quiet():
                    data = sys.stdin.read(2 * 1024 * 1024 + 1)
                    if len(data) > 2 * 1024 * 1024:
                        raise smoke.SmokeFailure("review_smoke_config_failed")
                    try:
                        configuration = json.loads(data)
                    except Exception:
                        raise smoke.SmokeFailure("review_smoke_config_failed") from None
                    if args.mode == "check-config":
                        smoke.check_config(configuration)
                    else:
                        smoke.check_publication(configuration)
                category = "review_smoke_config_passed" if args.mode == "check-config" else "review_port_publication_active"
            else:
                passphrase = smoke.credentials(confirm=args.mode == "serve")
                try:
                    with smoke.quiet():
                        remaining = deadline - (monotonic() - started)
                        if remaining <= 0:
                            raise smoke.SmokeFailure("review_browser_deadline")
                        if args.mode == "probe":
                            smoke.probe(passphrase, port=args.port)
                            category = "review_probe_passed"
                        else:
                            smoke.serve(passphrase, port=args.port, deadline=remaining,
                                container_bind=args.container_bind, report=lambda c: emit("ready", c))
                            # Docker resource cleanup is still the launcher's responsibility.
                            category = "review_browser_submission_verified"
                finally:
                    passphrase = None
            emit("ok", category)
            return 0
        except (smoke.SmokeFailure, ReviewStartupError) as exc:
            category = exc.category if isinstance(exc, smoke.SmokeFailure) else exc.code
            emit("error", category if category in smoke.CATEGORIES else "review_browser_smoke_failed")
            return 1
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2
    except ModelImportBlocked:
        emit("error", "review_smoke_model_import_blocked")
        return 1
    except InvalidInput:
        emit("error", "review_smoke_invalid_input")
        return 2
    except BaseException:
        emit("error", "review_browser_smoke_failed")
        return 1
    finally:
        builtins.__import__ = original_import
        if timer is not None:
            timer.cancel()


if __name__ == "__main__":
    raise SystemExit(main())
