"""Private, synthetic held-out review. --help/check-config never load models."""
from __future__ import annotations

from dataclasses import asdict
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_llm_research_assistant.evaluation import adapter_review as review
from agentic_llm_research_assistant.evaluation.human_review import ReviewStartupError, validate_review_credentials
from agentic_llm_research_assistant.evaluation.review_server import running_review_server
from agentic_llm_research_assistant.evaluation import inference_benchmark as supervision
from agentic_llm_research_assistant.finetuning import experiment as ex, comparison


def verify_inputs(adapter, previous):
    metadata = json.loads((adapter / "experiment.json").read_text())
    prior = json.loads(previous.read_text())
    manifest = json.loads((adapter / "artifact_manifest.json").read_text())
    if {p.name for p in adapter.iterdir() if p.is_file()} != set(manifest) | {"artifact_manifest.json"}:
        raise ValueError("Incomplete artifact manifest")
    for name, values in manifest.items():
        if Path(name).name != name:
            raise ValueError("Invalid manifest")
        raw = (adapter / name).read_bytes()
        if len(raw) != values["bytes"] or hashlib.sha256(raw).hexdigest() != values["sha256"]:
            raise ValueError("Artifact mismatch")
    settings = ex.Settings(**metadata["settings"])
    if (settings.image_id != review.IMAGE or settings.revision != review.REVISION or metadata["source_sha256"] != ex.source_hash()
            or metadata["dataset_sha256"] != ex.dataset_hash() or prior["dataset_sha256"] != ex.dataset_hash()
            or prior["source_sha256"] != ex.source_hash() or prior["settings"] != asdict(settings)
            or metadata["dependencies"] != ex.dependencies() or prior["dependencies"] != ex.dependencies()
            or prior["adapter_sha256"] != metadata["adapter_sha256"]
            or hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest() != metadata["adapter_sha256"]):
        raise ValueError("Provenance mismatch")
    return settings, hashlib.sha256(previous.read_bytes()).hexdigest()


def run_workers(session, script, settings, adapter, timeout, runner=supervision._run_worker):
    reports = []
    before = (ex.source_hash(), ex.dataset_hash(), review.review_fingerprint())
    expected = ex.load_splits()["heldout"]
    for arm in ("baseline", "adapter"):
        if session.stopped:
            break
        channel = session.begin_worker(arm, False)
        try:
            payload = dict(settings=asdict(settings), adapter=str(adapter), arm=arm, channel=channel.model_dump())
            child = runner([sys.executable, "-B", str(script), "--worker"], input=json.dumps(payload),
                           env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                           timeout=timeout, precision="nf4", progress=False)
            if child.returncode != 0:
                raise ValueError("Worker failed")
            report = json.loads(child.stdout)
            if (set(report) - {"arm", "records", "source_sha256", "dataset_sha256", "settings", "dependencies", "status", "review_sha256", "reason"}
                    or report.get("arm") != arm or report.get("status") not in {"ok", "cancelled", "error"}
                    or report.get("review_sha256") != before[2]):
                raise ValueError("Worker protocol mismatch")
            rows = report.get("records", [])
            comparison.validate_records(rows, expected[:len(rows)])
            if report["status"] == "ok" and (len(rows) != len(expected) or report.get("source_sha256") != before[0]
                    or report.get("dataset_sha256") != before[1] or report.get("settings") != asdict(settings)
                    or report.get("dependencies") != ex.dependencies()):
                raise ValueError("Worker provenance mismatch")
            # Explicit serialization excludes arbitrary subprocess fields and text.
            reports.append(dict(arm=arm, status=report["status"], records=rows,
                                acceptance=comparison.acceptance(report), metrics=comparison.summary(rows)))
        except Exception:
            reports.append(dict(arm=arm, status="error", reason="worker_failed_or_invalid_metadata", records=[]))
        finally:
            session.end_worker()
        if reports[-1]["status"] != "ok":
            break
    if (ex.source_hash(), ex.dataset_hash(), review.review_fingerprint()) != before:
        for report in reports:
            report.update(status="error", acceptance="FAIL", reason="reproducibility_failure")
    return reports


def main():
    import argparse
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError("Invalid arguments")
    parser = Parser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output")
    parser.add_argument("--review-container-bind", action="store_true")
    parser.add_argument("--idle-timeout", type=int, default=600)
    parser.add_argument("--worker-timeout", type=float, default=7200)
    parser.add_argument("--confirm-exclusive-gpu", action="store_true")
    passphrase = confirmation = session = None
    failure_category = "private_review_arguments_invalid"
    try:
        args = parser.parse_args()
        if args.check_config:
            failure_category = "private_review_config_invalid"
            text = sys.stdin.read(2_000_001)
            if len(text) > 2_000_000:
                raise ValueError("Configuration too large")
            review.check_compose(json.loads(text))
            print('{"status":"ok","category":"adapter_review_config_verified"}')
            return 0
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
        if args.worker:
            failure_category = "private_review_worker_failed"
            payload = json.loads(sys.stdin.read(16384))
            with ex.quiet_libraries():
                result = review.worker(payload)
            # Captured private controller pipe, never forwarded to the terminal.
            print(json.dumps(result, allow_nan=False), flush=True)
            return 0
        if (not args.confirm_exclusive_gpu or not args.adapter or not args.comparison or not args.output
                or not sys.stdin.isatty() or not 30 <= args.idle_timeout <= 3600
                or not math.isfinite(args.worker_timeout) or not 60 <= args.worker_timeout <= 14400):
            raise ValueError("Invalid interactive configuration")
        failure_category = "private_review_output_invalid"
        output = ex.fresh_path(args.output, "outputs")
        failure_category = "private_review_provenance_failed"
        settings, previous_hash = verify_inputs(args.adapter, args.comparison)
        failure_category = "private_review_dependencies_failed"
        ex.require_dependencies()
        failure_category = "private_review_credentials_unavailable"
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            passphrase = getpass.getpass("Temporary private-review passphrase (16+ characters): ")
            confirmation = getpass.getpass("Confirm temporary passphrase: ")
        validate_review_credentials(passphrase, confirmation)
        failure_category = "private_review_session_initialization_failed"
        session = review.AdapterSession(passphrase, idle_timeout=args.idle_timeout)
        passphrase = confirmation = None
        failure_category = "private_review_fingerprint_failed"
        fingerprint = review.review_fingerprint()
        failure_category = "private_review_server_initialization_failed"
        with running_review_server(session, container_bind=args.review_container_bind, app_factory=review.app):
            print('{"status":"ready","category":"adapter_review_ready"}', flush=True)
            failure_category = "private_review_execution_failed"
            reports = run_workers(session, Path(__file__).resolve(), settings, args.adapter, args.worker_timeout)
        failure_category = "private_review_metadata_write_failed"
        metadata = dict(schema=1, scope="new_heldout_human_review_rerun", original_answers_recovered=False,
                        original_comparison_sha256=previous_hash, settings=asdict(settings), reports=reports,
                        human_decisions=session.decisions,
                        source_sha256=ex.source_hash(), dataset_sha256=ex.dataset_hash(), review_sha256=fingerprint,
                        dependencies=ex.dependencies(), improvement="NOT_ESTABLISHED")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, allow_nan=False, indent=2)
        print('{"status":"completed","category":"private_review_metadata_saved"}')
        return 0 if len(reports) == 2 and all(r.get("acceptance") == "PASS" for r in reports) else 1
    except SystemExit as exc:
        return 0 if exc.code == 0 else 1
    except ReviewStartupError as exc:
        print(json.dumps(dict(status="error", category=exc.code)))
        return 1
    except BaseException:
        # Set only by fixed stage literals, never by exception or request text.
        print(json.dumps(dict(status="error", category=failure_category)))
        return 1
    finally:
        passphrase = confirmation = None
        if session is not None:
            try:
                session.close()
            except Exception:
                print('{"status":"error","category":"private_review_cleanup_failed"}')
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
