"""Serial fixed-synthetic-evidence quality evaluation; --help loads no ML models."""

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
    parser.add_argument("--revision", help="Cached immutable 40-character checkpoint revision.")
    parser.add_argument("--code-version", help="40-character source commit; record dirty changes separately.")
    parser.add_argument("--image-id", help="Immutable benchmark image ID (sha256:...).")
    parser.add_argument("--pilot", action="store_true", help="Run the fixed six-fixture pilot.")
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worker-timeout", type=float, default=600.0)
    parser.add_argument("--review-local", action="store_true", help="Authenticated synthetic-only browser review; requires an interactive terminal.")
    parser.add_argument("--review-port", type=int, default=8765)
    parser.add_argument("--review-idle-timeout", type=int, default=600)
    parser.add_argument("--review-container-bind", action="store_true",
                        help="Opt in to container-wide binding; publish only on host 127.0.0.1.")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--confirm-exclusive-gpu", action="store_true")
    parser.add_argument("--review-in-memory", action="store_true", help=(
        "Single precision, attached-debugger worker only: set human labels in Variables; never print drafts."))
    parser.add_argument("--attached-worker", action="store_true", help=(
        "Explicit single-process debugger mode; requires --review-in-memory and GPU exclusivity."))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    from agentic_llm_research_assistant.evaluation.answer_quality import (
        QualitySettings, acceptance_gates, run_quality_worker, run_quality_workers, sources_comparable,
    )

    if args.worker:
        try:
            from agentic_llm_research_assistant.evaluation.human_review import WorkerChannel, WorkerReviewer
            payload = json.loads(sys.stdin.read(32768))
            reviewer = None
            if "settings" in payload:
                if set(payload) != {"settings", "review_channel"}:
                    return 2
                settings = QualitySettings.model_validate(payload["settings"])
                if not settings.review_local:
                    return 2
                reviewer = WorkerReviewer(WorkerChannel.model_validate(payload["review_channel"]), settings.precision)
            else:
                settings = QualitySettings.model_validate(payload)
            try:
                result = run_quality_worker(settings, reviewer=reviewer)
            finally:
                if reviewer is not None:
                    reviewer.close()
            print(result.model_dump_json(), flush=True)
            return 0
        except Exception:
            return 2
    if not args.confirm_exclusive_gpu:
        parser.error("Confirm exclusive GPU use before running quality workers.")
    try:
        if not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0:
            raise ValueError("Invalid timeout")
        if args.review_container_bind and not args.review_local:
            raise ValueError("Container review binding requires local review")
        if args.review_local and (args.review_in_memory or args.attached_worker or not sys.stdin.isatty()):
            raise ValueError("Local review requires an interactive terminal and exclusive mode")
        modes = list(dict.fromkeys(args.precisions))
        if args.reverse_order:
            modes.reverse()
        if args.review_in_memory or args.attached_worker:
            if not (args.review_in_memory and args.attached_worker and len(modes) == 1
                    and sys.gettrace() is not None):
                raise ValueError("Review requires one attached debugger worker")
        settings = [QualitySettings(precision=mode, revision=args.revision,
                                    code_version=args.code_version, image_id=args.image_id,
                                    pilot=args.pilot, seed=args.seed,
                                    review_in_memory=args.review_in_memory,
                                    review_local=args.review_local,
                                    review_idle_timeout=args.review_idle_timeout) for mode in modes]
    except Exception:
        print('{"status":"error","error_code":"invalid_input"}')
        return 2
    if args.attached_worker:
        # This explicit debugger process is itself the sole worker. No subprocess,
        # automatic timeout, or second model is created while a reviewer is paused.
        results = [run_quality_worker(settings[0], progress=not args.no_progress)]
    elif args.review_local:
        from agentic_llm_research_assistant.evaluation.human_review import ReviewStartupError, validate_review_credentials
        passphrase = confirmation = None
        try:
            import getpass
            import warnings
            from agentic_llm_research_assistant.evaluation.human_review import ReviewSession
            from agentic_llm_research_assistant.evaluation.review_server import running_review_server
            try:
                with warnings.catch_warnings():
                    # Refuse a fallback that might echo a passphrase to the terminal.
                    warnings.simplefilter("error", getpass.GetPassWarning)
                    passphrase = getpass.getpass("Choose a temporary review passphrase (16+ characters; not saved): ")
                    confirmation = getpass.getpass("Confirm the temporary review passphrase: ")
                validate_review_credentials(passphrase, confirmation)
            except (Exception, KeyboardInterrupt):
                raise ReviewStartupError("review_credentials_invalid") from None
            try:
                session = ReviewSession(passphrase, args.review_port, args.review_idle_timeout)
            except ReviewStartupError:
                raise
            except Exception:
                raise ReviewStartupError("review_session_initialization_failed") from None
            finally:
                passphrase = confirmation = None
            with running_review_server(session, container_bind=args.review_container_bind):
                print(f"Synthetic review: http://127.0.0.1:{args.review_port} (sign in with your temporary passphrase)",
                      file=sys.stderr, flush=True)
                results = run_quality_workers(Path(__file__).resolve(), settings,
                    timeout=args.worker_timeout, progress=not args.no_progress, review_session=session)
        except ReviewStartupError as exc:
            print(json.dumps({"status": "error", "error_code": exc.code}))
            return 2
        except Exception:
            print('{"status":"error","error_code":"review_unavailable"}')
            return 2
        finally:
            passphrase = confirmation = None
    else:
        results = run_quality_workers(Path(__file__).resolve(), settings,
                                      timeout=args.worker_timeout, progress=not args.no_progress)
    reports = []
    absolute = {}
    for result in results:
        gates = acceptance_gates(result)
        state = ("FAIL" if result.status == "error" or any(g.failed for g in gates) else
                 "PENDING" if any(g.ungraded for g in gates) else "PASS")
        absolute[result.settings.precision] = state
        reports.append({"result": result.model_dump(mode="json"),
                        "gates": [g.model_dump() for g in gates], "acceptance": state})
    # No quantized recommendation until an absolute, independently graded FP16 pass.
    eligible = (absolute.get("fp16") == "PASS" and len(absolute) >= 2
                and len(results) == len(settings) and all(state == "PASS" for state in absolute.values())
                and sources_comparable(results))
    print(json.dumps({"reports": reports,
                      "source_comparison": "VERIFIED" if sources_comparable(results) else "BLOCKED",
                      "relative_comparison": "ELIGIBLE" if eligible else "BLOCKED"},
                     allow_nan=False), flush=True)
    return 1 if any(state == "FAIL" for state in absolute.values()) else (
        3 if any(state == "PENDING" for state in absolute.values()) else 0)


if __name__ == "__main__":
    raise SystemExit(main())
