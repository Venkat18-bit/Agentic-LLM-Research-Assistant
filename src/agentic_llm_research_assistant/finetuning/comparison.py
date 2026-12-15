"""Fixed-evidence comparison. Raw answers never leave worker memory."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from . import experiment as ex

DIMENSIONS = ("factual_correctness", "conditional_reasoning", "unsupported_claims")


def review_in_memory(item: dict, answer: str) -> dict:
    """With an attached debugger, independently set labels in Variables here.

    PASS means the criterion is satisfied (including no unsupported claims),
    FAIL means violated; conditional reasoning can be NOT_APPLICABLE otherwise.
    Never print/export the item or answer. Reference answers are hand-authored.
    """
    grades = {name: "UNGRADED" for name in DIMENSIONS}
    return grades  # Optional human-review breakpoint. No model verdict is ground truth.


def score(item, answer, grades=None):
    state, source = ex.citation(answer, item)
    expected_state, expected_source = ex.citation(item["answer"], item)
    values = grades or {name: "UNGRADED" for name in DIMENSIONS}
    if set(values) != set(DIMENSIONS) or any(v not in {"PASS", "FAIL", "UNGRADED", "NOT_APPLICABLE"} for v in values.values()):
        raise ValueError("Invalid independent grades")
    if values["factual_correctness"] == "NOT_APPLICABLE" or values["unsupported_claims"] == "NOT_APPLICABLE":
        raise ValueError("These criteria require review for every output")
    if item["category"] == "condition" and values["conditional_reasoning"] == "NOT_APPLICABLE":
        raise ValueError("Conditional fixtures require conditional review")
    exact = answer.strip() == item["answer"].strip()
    abstention = (state == "abstained") == (expected_state == "abstained")
    citation_ok = state != "invalid" and (state == "abstained" or source == expected_source)
    # Matching a reference is a conservative automatic metric, not human approval.
    return dict(id=item["id"], category=item["category"], exact_reference_match=exact,
                abstention_correct=abstention, citation_valid=state != "invalid",
                expected_source_selected=citation_ok, grades=values)


def worker(settings: ex.Settings, arm: str, adapter: Path, human=False):
    import torch
    ex.seed_all(settings.seed)
    start, data = ex.source_hash(), ex.dataset_hash()
    tokenizer, model = ex.load_base(settings)
    if arm == "adapter":
        model = ex.load_adapter(model, adapter, settings)
    model.eval()
    rows = []
    for item in ex.load_splits()["heldout"]:
        ids = ex.chat_tokens(tokenizer, ex.messages(item), True)
        if len(ids) + 96 > settings.sequence_length:
            raise ValueError("Evaluation context exceeds fixed budget")
        inputs = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.inference_mode():
            output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=96,
                                    do_sample=False, num_beams=1, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.decode(output[0, len(ids):], skip_special_tokens=True)
        rows.append(score(item, answer, review_in_memory(item, answer) if human else None))
        answer = None
    if ex.source_hash() != start or ex.dataset_hash() != data:
        raise ValueError("Inputs changed during evaluation")
    return dict(arm=arm, records=rows, source_sha256=start, dataset_sha256=data,
                settings=asdict(settings), dependencies=ex.dependencies(), status="ok")


def acceptance(report):
    if report.get("status") != "ok":
        return "FAIL"
    rows = report["records"]
    if not rows or any(not r["abstention_correct"] or not r["expected_source_selected"] or "FAIL" in r["grades"].values() for r in rows):
        return "FAIL"
    return "PENDING" if any("UNGRADED" in r["grades"].values() for r in rows) else "PASS"


def summary(rows):
    result = {name: {"passed": sum(row[name] for row in rows), "denominator": len(rows)}
              for name in ("exact_reference_match", "abstention_correct", "citation_valid", "expected_source_selected")}
    for name in DIMENSIONS:
        labels = [row["grades"][name] for row in rows]
        result[name] = {"passed": labels.count("PASS"), "failed": labels.count("FAIL"),
                        "ungraded": labels.count("UNGRADED"), "not_applicable": labels.count("NOT_APPLICABLE")}
    return result


def validate_records(rows, expected):
    keys = {"id", "category", "exact_reference_match", "abstention_correct", "citation_valid", "expected_source_selected", "grades"}
    if len(rows) != len(expected):
        raise ValueError("Incomplete worker result")
    for row, item in zip(rows, expected):
        if (set(row) != keys or row["id"] != item["id"] or row["category"] != item["category"]
                or any(type(row[k]) is not bool for k in keys - {"id", "category", "grades"})
                or set(row["grades"]) != set(DIMENSIONS)
                or any(v not in {"PASS", "FAIL", "UNGRADED", "NOT_APPLICABLE"} for v in row["grades"].values())):
            raise ValueError("Invalid privacy-safe worker record")
        if (row["grades"]["factual_correctness"] == "NOT_APPLICABLE"
                or row["grades"]["unsupported_claims"] == "NOT_APPLICABLE"
                or (item["category"] == "condition" and row["grades"]["conditional_reasoning"] == "NOT_APPLICABLE")):
            raise ValueError("Invalid grading scope")


def compare(script, settings, adapter, output, timeout=900):
    """Fresh, serial processes; kill/reap is provided by subprocess.run timeout."""
    if output.exists():
        raise FileExistsError("Existing evaluation results cannot be replaced")
    start = ex.source_hash()
    adapter_hash = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    reports = []
    for arm in ("baseline", "adapter"):
        try:
            payload = dict(arm=arm, settings=asdict(settings), adapter=str(adapter))
            child = subprocess.run([sys.executable, "-B", str(script), "--worker"], input=json.dumps(payload),
                                   capture_output=True, text=True, timeout=timeout)
            result = json.loads(child.stdout) if child.returncode == 0 else {}
            expected = ex.load_splits()["heldout"]
            validate_records(result.get("records", []), expected)
            if (result.get("status") != "ok" or result.get("arm") != arm
                    or result.get("source_sha256") != start or ex.source_hash() != start
                    or result.get("dataset_sha256") != ex.dataset_hash()
                    or result.get("settings") != asdict(settings)
                    or hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest() != adapter_hash
                    or [r["id"] for r in result["records"]] != [r["id"] for r in expected]):
                raise ValueError("Worker provenance mismatch")
        except Exception:
            result = dict(arm=arm, status="error", category="worker_failed_or_provenance_mismatch")
        reports.append(result)
    # Allowlist every serialized field, never forward arbitrary worker text.
    safe = []
    for report in reports:
        if report["status"] != "ok":
            safe.append(report)
            continue
        records = []
        for row in report["records"]:
            records.append({key: row[key] for key in ("id", "category", "exact_reference_match", "abstention_correct",
                                                      "citation_valid", "expected_source_selected", "grades")})
        safe.append(dict(arm=report["arm"], status="ok", records=records, acceptance=acceptance(report), metrics=summary(records)))
    final = dict(schema=1, model_id=ex.MODEL_ID, dataset_version=ex.DATASET_VERSION, settings=asdict(settings), dataset_sha256=ex.dataset_hash(),
                 source_sha256=start, dependencies=ex.dependencies(), reports=safe,
                 adapter_sha256=adapter_hash,
                 improvement="NOT_ESTABLISHED", scope="fixed_evidence_drafting_only")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(final, stream, allow_nan=False, indent=2)
    return final
