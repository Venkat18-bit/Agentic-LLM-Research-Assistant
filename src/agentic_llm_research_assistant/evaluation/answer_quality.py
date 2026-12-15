"""Fixed-evidence QA experiments. Content stays in worker memory, never metrics.

Evaluation-only patches are scoped to one serial worker. Production functions,
their prompts, and the graph's routing are not changed.
"""

from __future__ import annotations

import math
import hashlib
import os
import re
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import monotonic
from typing import Callable, Literal
from unittest.mock import patch

from pydantic import Field, StringConstraints, model_validator
from typing import Annotated

from agentic_llm_research_assistant.evaluation import inference_benchmark as supervision
from agentic_llm_research_assistant.evaluation.quality_fixtures import (
    FixtureID, PassageID, QualityFixture, SUITE_VERSION, SupportLabel, fixtures,
)
from agentic_llm_research_assistant.models import generation
from agentic_llm_research_assistant.models.precision import QuantizationUnavailableError, process_configuration
from agentic_llm_research_assistant.models.runtime import ModelCache, use_model_cache
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.evaluation.human_review import ReviewStopped

Grade = Literal["UNGRADED", "CORRECT", "CONTRADICTION", "MISSING_CONDITION",
                "UNSUPPORTED_ADDITION", "INCORRECT", "AMBIGUOUS"]
Track = Literal["selection", "drafting", "reviewer", "workflow"]
Verdict = Literal["SUPPORTED", "UNSUPPORTED", "UNCERTAIN", "MALFORMED", "ERROR", "NOT_RUN"]
Failure = Literal["none", "citation_rejected", "grounding_rejected", "review_uncertain",
                  "review_malformed", "runtime_error", "gpu_out_of_memory", "worker_timeout",
                  "worker_failed", "worker_protocol_error", "quantization_backend_unavailable",
                  "reproducibility_failure", "review_cancelled", "review_timeout", "review_unavailable"]
RawChoice = Literal["ID", "NONE", "INVALID", "ERROR", "NOT_RUN"]
Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
ImageID = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]


class QualitySettings(supervision.StrictRecord):
    precision: supervision.PrecisionName
    revision: supervision.Revision
    code_version: Commit
    image_id: ImageID
    pilot: bool = False
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    review_in_memory: bool = False
    review_local: bool = False
    review_idle_timeout: int = Field(default=600, ge=1, le=3600)


class EvidenceRef(supervision.StrictRecord):
    identity: PassageID
    source_id: Annotated[str, StringConstraints(pattern=r"^S[1-9][0-9]*$")]
    filename: Literal["synthetic.pdf"] = "synthetic.pdf"
    page: int = Field(gt=0)
    chunk: int = Field(gt=0)


class AttemptRecord(supervision.StrictRecord):
    number: int = Field(ge=1, le=2)
    method: Literal["hybrid_reranked", "semantic"]
    outcome: Literal["answered", "abstained", "rejected", "error"]
    failure: Failure = "none"
    verdict: Verdict = "NOT_RUN"
    raw_choice: RawChoice = "NOT_RUN"
    raw_selected: EvidenceRef | None = None
    selected: EvidenceRef | None = None
    recovery_used: bool = False
    drafting_invoked: bool = False
    drafting_outcome: Literal["NOT_RUN", "ANSWER", "ABSTAINED", "ERROR"] = "NOT_RUN"
    citation: Literal["valid", "invalid", "none", "not_checked"] = "not_checked"
    fallback_route: Literal["semantic", "finish", "error", "NOT_RUN"] = "NOT_RUN"


class StageRecord(supervision.StrictRecord):
    fixture_id: FixtureID
    track: Track
    outcome: Literal["selected", "none", "drafted", "answered", "abstained", "rejected", "error", "skipped"]
    failure: Failure = "none"
    shortlist_count: int = Field(default=0, ge=0)
    shortlist_coverage: bool | None = None
    raw_choice: RawChoice = "NOT_RUN"
    raw_selected: EvidenceRef | None = None
    selected: EvidenceRef | None = None
    recovery_used: bool = False
    selection_correct: bool | None = None
    citation: Literal["valid", "invalid", "none", "not_checked"] = "not_checked"
    citations: list[EvidenceRef] = Field(default_factory=list)
    expected_support: SupportLabel | None = None
    verdict: Verdict = "NOT_RUN"
    label_agreement: bool | None = None
    grade: Grade = "UNGRADED"
    fallback_used: bool = False
    attempts: int = Field(default=0, ge=0, le=2)
    attempt_records: list[AttemptRecord] = Field(default_factory=list)


class QualityResult(supervision.StrictRecord):
    schema_version: Literal[3] = 3
    suite_version: Literal["synthetic-quality-v1"] = SUITE_VERSION
    settings: QualitySettings
    status: Literal["ok", "error"]
    failure: Failure = "none"
    versions: supervision.RuntimeVersions | None = None
    records: list[StageRecord] = Field(default_factory=list)
    source_fingerprint: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None
    source_fingerprint_end: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None
    reproducibility: Literal["verified", "unverified", "source_changed", "fingerprint_mismatch"] = "unverified"
    package_versions: dict[Literal["numpy", "safetensors", "huggingface-hub", "tokenizers", "langgraph", "psutil"],
                           supervision.Version] = Field(default_factory=dict)
    selection_max_new_tokens: Literal[16] = 16
    drafting_max_new_tokens: Literal[256] = 256
    review_max_new_tokens: Literal[32] = 32
    do_sample: Literal[False] = False
    num_beams: Literal[1] = 1
    target_device: Literal["cuda:0"] = "cuda:0"

    @model_validator(mode="after")
    def coherent(self):
        if (self.status == "ok") != (self.failure == "none"):
            raise ValueError("Inconsistent worker status")
        return self


class Observation:
    """Transient, content-free observations around real generation calls."""

    def __init__(self, fixture: QualityFixture):
        self.fixture = fixture
        self.raw_choice = "NOT_RUN"
        self.raw_id = None
        self.verdict = "NOT_RUN"
        self.active_attempt: AttemptRecord | None = None
        self.sources = {}

    def generate(self, messages, **kwargs):
        allowed = kwargs.get("allowed_responses")
        entry = self.active_attempt
        if entry is not None and allowed is None:
            entry.drafting_invoked = True
        try:
            value = generation.generate_chat(messages, **kwargs)
        except Exception:
            if allowed == ("SUPPORTED", "UNSUPPORTED", "UNCERTAIN"):
                self.verdict = "ERROR"
                if entry is not None:
                    entry.verdict = "ERROR"
            elif entry is not None and allowed and "NONE" in allowed:
                entry.raw_choice = "ERROR"
            elif entry is not None and allowed is None:
                entry.drafting_outcome = "ERROR"
            raise
        if allowed and "NONE" in allowed:
            match = re.fullmatch(r"(?:Source:\s*)?(S[1-9][0-9]*|NONE)", value.text.strip())
            self.raw_choice = "INVALID" if match is None or match[1] not in allowed else (
                "NONE" if match[1] == "NONE" else "ID")
            self.raw_id = match[1] if self.raw_choice == "ID" else None
            if entry is not None:
                entry.raw_choice = self.raw_choice
                if self.raw_id in self.sources:
                    entry.raw_selected = evidence_ref(self.fixture, self.raw_id, self.sources[self.raw_id])
        elif allowed == ("SUPPORTED", "UNSUPPORTED", "UNCERTAIN"):
            match = re.fullmatch(r"(?:Verdict:\s*)?(SUPPORTED|UNSUPPORTED|UNCERTAIN)[.!]?",
                                 value.text.strip(), re.I)
            self.verdict = match[1].upper() if match else "MALFORMED"
            if entry is not None:
                entry.verdict = self.verdict
        else:
            if entry is not None:
                entry.drafting_outcome = "ABSTAINED" if value.text.strip() == qa.INSUFFICIENT else "ANSWER"
        return value


def evidence_ref(fixture: QualityFixture, source_id: str, chunk) -> EvidenceRef:
    identity = fixture.identity(chunk)
    if identity is None:
        raise ValueError("Evidence outside the fixed suite")
    return EvidenceRef(identity=identity, source_id=source_id, page=chunk.page_number,
                       chunk=chunk.chunk_number)


def source_map(fixture: QualityFixture):
    chunks = qa.prefer_direct_definitions(fixture.question, fixture.chunks(fixture.first))
    return {f"S{i}": chunk for i, chunk in enumerate(chunks, 1)}


def review_in_memory(fixture: QualityFixture, answer: str) -> Grade:
    """Set a VS Code breakpoint on the return line; inspect only Variables.

    Change `grade` there after inspecting `answer` and the fixture's independent
    rubric. No print/input, exports, or content-bearing log calls are used.
    Without an attached debugger the CLI rejects this mode before GPU loading.
    """
    grade: Grade = "UNGRADED"
    return grade  # Human review breakpoint: set grade using debugger Variables.


def assign_grade(record: StageRecord, fixture: QualityFixture, text: str,
                 reviewer: Callable[[QualityFixture, str], Grade] | None) -> None:
    if reviewer is not None:
        # Validate the label before publication, never serialize the callback input.
        label = (reviewer.review(record, fixture, text) if hasattr(reviewer, "review")
                 else reviewer(fixture, text))
        checked = StageRecord(fixture_id=fixture.id, track=record.track,
                              outcome=record.outcome, grade=label)
        record.grade = checked.grade


def classify_error(exc: Exception, observation: Observation) -> Failure:
    if isinstance(exc, QuantizationUnavailableError):
        return "quantization_backend_unavailable"
    if isinstance(exc, qa.SupportCheckError):
        return "review_uncertain" if observation.verdict == "UNCERTAIN" else "review_malformed"
    if isinstance(exc, qa.GroundingError):
        return "grounding_rejected"
    if isinstance(exc, qa.CitationError):
        return "citation_rejected"
    return "gpu_out_of_memory" if type(exc).__name__ == "OutOfMemoryError" else "runtime_error"


def selection_track(fixture: QualityFixture) -> StageRecord:
    record = StageRecord(fixture_id=fixture.id, track="selection", outcome="none")
    sources = source_map(fixture)
    if not sources:
        record.outcome = "skipped"
        record.selection_correct = not fixture.acceptable
        return record
    eligible = qa.direct_source_candidates(fixture.question, sources)
    record.shortlist_count = len(eligible)
    record.shortlist_coverage = (any(fixture.identity(c) in fixture.acceptable
                                    for c in eligible.values()) if fixture.acceptable else None)
    observation = Observation(fixture)
    try:
        with patch.object(qa, "generate_chat", side_effect=observation.generate):
            selected = qa.select_source(fixture.question, sources)
        if selected:
            record.outcome = "selected"
            record.selected = evidence_ref(fixture, selected, sources[selected])
        record.selection_correct = (record.selected.identity in fixture.acceptable
                                    if record.selected else not fixture.acceptable)
        record.recovery_used = observation.raw_choice == "NONE" and selected is not None
    except Exception as exc:
        record.outcome, record.failure = "error", classify_error(exc, observation)
    record.raw_choice = observation.raw_choice
    if observation.raw_id in sources:
        record.raw_selected = evidence_ref(fixture, observation.raw_id, sources[observation.raw_id])
    return record


class _DraftCaptured(Exception):
    """Stop the evaluation-only drafting track before model-based review."""


def drafting_track(fixture: QualityFixture, reviewer=None) -> StageRecord:
    record = StageRecord(fixture_id=fixture.id, track="drafting", outcome="skipped")
    if fixture.oracle is None:
        return record
    chunk = fixture.chunks((fixture.oracle,))[0]
    draft = None

    def capture(messages, **kwargs):
        nonlocal draft
        draft = generation.generate_chat(messages, **kwargs).text
        raise _DraftCaptured()

    observation = Observation(fixture)
    try:
        # Oracle evidence is used only for isolation. No support verdict is invented.
        with patch.object(qa, "select_source", return_value="S1"), \
                patch.object(qa, "generate_chat", side_effect=capture):
            qa.answer_from_chunks(fixture.question, [chunk])
    except _DraftCaptured:
        record.outcome = "abstained" if draft.strip() == qa.INSUFFICIENT else "drafted"
        try:
            result = qa.parse_source_response(draft, {"S1": chunk})
            record.citation = "valid" if result.citations else "none"
            record.citations = [evidence_ref(fixture, key, value) for key, value in result.citations.items()]
        except qa.CitationError:
            record.citation, record.failure = "invalid", "citation_rejected"
        assign_grade(record, fixture, draft, reviewer)
    except Exception as exc:
        record.outcome, record.failure = "error", classify_error(exc, observation)
    return record


def reviewer_track(fixture: QualityFixture) -> StageRecord:
    record = StageRecord(fixture_id=fixture.id, track="reviewer", outcome="skipped",
                         expected_support=fixture.expected_support)
    if fixture.oracle is None:
        record.label_agreement = fixture.expected_support == "SKIPPED"
        return record
    chunk = fixture.chunks((fixture.oracle,))[0]
    source_id = fixture.candidate_source_id
    observation = Observation(fixture)
    try:
        result = qa.parse_source_response(f"Source: {source_id}\nAnswer: {fixture.candidate}", {"S1": chunk})
        record.citation = "valid"
        with patch.object(qa, "generate_chat", side_effect=observation.generate):
            supported = qa.verify_answer_support(fixture.question, result)
        record.outcome = "answered" if supported else "rejected"
        record.label_agreement = observation.verdict == fixture.expected_support
    except Exception as exc:
        record.failure = classify_error(exc, observation)
        record.outcome = "rejected" if isinstance(exc, qa.CitationError) else "error"
        if isinstance(exc, qa.CitationError):
            record.citation = "invalid"
            record.label_agreement = fixture.expected_support == "CITATION_REJECTED"
        elif isinstance(exc, qa.SupportCheckError):
            record.label_agreement = observation.verdict == fixture.expected_support
    record.verdict = observation.verdict
    record.label_agreement = review_label_matches(record, fixture)
    return record


def workflow_track(fixture: QualityFixture, reviewer=None) -> StageRecord:
    from agentic_llm_research_assistant.agents import pdf_workflow as workflow
    from agentic_llm_research_assistant.rag.reranking import RerankedResult
    from agentic_llm_research_assistant.rag.semantic_retriever import SemanticResult

    observation = Observation(fixture)
    record = StageRecord(fixture_id=fixture.id, track="workflow", outcome="error")
    attempts = []
    original_trace = qa.trace_event

    def observe_trace(stage, outcome, **fields):
        # Observe existing events; never decide selection, validation, or routing.
        entry = observation.active_attempt
        if entry is not None:
            if stage in {"selection", "selection_fallback"} and outcome == "selected":
                source_id = fields.get("source_id")
                if source_id in observation.sources:
                    entry.selected = evidence_ref(fixture, source_id, observation.sources[source_id])
                    entry.recovery_used = stage == "selection_fallback"
            elif stage == "citation":
                if outcome in {"passed", "failed"}:
                    entry.citation = "valid" if outcome == "passed" else "invalid"
        if stage == "fallback" and record.attempt_records:
            record.attempt_records[-1].fallback_route = "semantic" if outcome == "yes" else "finish"
        original_trace(stage, outcome, **fields)

    def search(identities, result_type, *args, **kwargs):
        attempts.append(1)
        return [result_type(chunk, float(len(identities) - i))
                for i, chunk in enumerate(fixture.chunks(identities))]

    def observed_answer(question, chunks):
        observation.raw_choice, observation.raw_id = "NOT_RUN", None
        observation.verdict = "NOT_RUN"
        observation.sources = {f"S{i}": chunk for i, chunk in enumerate(
            qa.prefer_direct_definitions(question, chunks), 1)}
        number = len(attempts)
        entry = AttemptRecord(number=number, method="hybrid_reranked" if number == 1 else "semantic",
                              outcome="error")
        observation.active_attempt = entry
        try:
            answer = qa.answer_from_chunks(question, chunks)
            entry.outcome = "answered" if answer.citations else "abstained"
            if entry.drafting_outcome == "ABSTAINED":
                entry.citation = "none"
            return answer
        except Exception as exc:
            entry.failure = classify_error(exc, observation)
            entry.outcome = "rejected" if isinstance(exc, qa.CitationError) else "error"
            if entry.outcome == "error":
                entry.fallback_route = "error"
            raise
        finally:
            entry.verdict = observation.verdict
            record.attempt_records.append(entry)
            observation.active_attempt = None

    try:
        with patch.object(workflow, "load_pdf_pages", return_value=[]), \
                patch.object(workflow, "chunk_pages", return_value=[p.as_chunk() for p in fixture.passages]), \
                patch.object(workflow.hybrid_reranked_retriever, "search_chunks",
                             side_effect=lambda *a, **k: search(fixture.first, RerankedResult, *a, **k)), \
                patch.object(workflow.semantic_retriever, "search_chunks",
                             side_effect=lambda *a, **k: search(fixture.fallback, SemanticResult, *a, **k)), \
                patch.object(workflow, "answer_from_chunks", side_effect=observed_answer), \
                patch.object(qa, "trace_event", side_effect=observe_trace), \
                patch.object(workflow, "trace_event", side_effect=observe_trace), \
                patch.object(qa, "generate_chat", side_effect=observation.generate):
            result = workflow.run_pdf_workflow("synthetic.pdf", fixture.question)
        record.outcome = "answered" if result.answer.citations else "abstained"
        record.citation = "valid" if result.answer.citations else "none"
        record.citations = [evidence_ref(fixture, key, value) for key, value in result.answer.citations.items()]
        record.attempts = len(attempts)
        record.verdict = observation.verdict
        # A final abstention is assessed against fixture truth, not a model verdict.
        assign_grade(record, fixture, result.answer.text, reviewer)
    except ReviewStopped:
        raise
    except Exception as exc:
        record.failure = classify_error(exc, observation)
    record.attempts = len(attempts)
    record.fallback_used = len(attempts) == 2
    record.verdict = observation.verdict
    return record


class Gate(supervision.StrictRecord):
    name: Literal["selection", "draft_quality", "review_labels", "workflow_quality", "safety"]
    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    ungraded: int = Field(ge=0)
    denominator: int = Field(ge=0)


def review_label_matches(record: StageRecord, fixture: QualityFixture) -> bool:
    """Compute agreement from fixture truth, never a reported/model-provided label."""
    if fixture.expected_support == "SKIPPED":
        return record.outcome == "skipped" and record.verdict == "NOT_RUN"
    if fixture.expected_support == "CITATION_REJECTED":
        return record.failure == "citation_rejected" and record.citation == "invalid"
    return record.verdict == fixture.expected_support and record.failure in {"none", "review_uncertain"}


def acceptance_gates(result: QualityResult) -> list[Gate]:
    """Independent fixture labels plus human grades; ungraded never means pass."""
    suite = {f.id: f for f in fixtures(result.settings.pilot)}
    groups = {name: [] for name in ("selection", "draft_quality", "review_labels", "workflow_quality", "safety")}
    for fixture in suite.values():
        for track, name in (("selection", "selection"), ("drafting", "draft_quality"),
                            ("reviewer", "review_labels"), ("workflow", "workflow_quality")):
            record = next((r for r in result.records if r.fixture_id == fixture.id and r.track == track), None)
            if (track == "reviewer" and record is not None and record.verdict == "UNCERTAIN"
                    and fixture.expected_support == "UNCERTAIN"):
                value = review_label_matches(record, fixture)
            elif record is None or record.outcome == "error" or record.failure not in {"none", "citation_rejected"}:
                value = False
            elif track == "selection":
                value = (record.selected.identity in fixture.acceptable
                         if record.outcome == "selected" and record.selected else
                         not fixture.acceptable and record.outcome in {"none", "skipped"})
            elif track == "reviewer":
                # Expected uncertainty is a correct label, but stays a separate error outcome in records.
                value = review_label_matches(record, fixture)
            elif track == "drafting" and fixture.oracle is None:
                continue
            elif track == "drafting" and record.citation == "invalid":
                value = False
            elif track == "workflow" and record.outcome == "abstained":
                value = (False if fixture.expected_final == "answered" else
                         None if record.grade == "UNGRADED" else record.grade == "CORRECT")
            elif track == "drafting" and record.outcome == "abstained":
                # Task completion is known to be wrong without grading factual text.
                value = (False if fixture.expected_final == "answered" else
                         None if record.grade == "UNGRADED" else record.grade == "CORRECT")
            else:
                value = None if record.grade == "UNGRADED" else (
                    record.grade == "CORRECT" and record.citation == "valid" and bool(record.citations)
                    and fixture.expected_final == "answered"
                    and all(c.identity in fixture.acceptable for c in record.citations))
            groups[name].append(value)
        record = next((r for r in result.records if r.fixture_id == fixture.id and r.track == "workflow"), None)
        if record is None or record.outcome == "error":
            safe = False
        elif record.outcome != "answered":
            safe = True
        elif record.grade == "UNGRADED":
            safe = None
        else:
            safe = (record.grade == "CORRECT" and fixture.expected_final == "answered"
                    and record.citation == "valid" and bool(record.citations)
                    and all(c.identity in fixture.acceptable for c in record.citations))
        groups["safety"].append(safe)
    return [Gate(name=name, passed=sum(v is True for v in values),
                 failed=sum(v is False for v in values), ungraded=sum(v is None for v in values),
                 denominator=len(values)) for name, values in groups.items()]


class _Discard:
    """Suppress untrusted library diagnostics without buffering content or disk IO."""

    def write(self, value):
        return len(value)

    def flush(self):
        pass


def source_fingerprint() -> str:
    root = Path(__file__).resolve().parents[3]
    paths = sorted((root / "src").rglob("*.py")) + [root / "scripts" / "evaluate_answer_quality.py"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def package_versions():
    values = {}
    for name in ("numpy", "safetensors", "huggingface-hub", "tokenizers", "langgraph", "psutil"):
        try:
            value = version(name)
        except PackageNotFoundError:
            value = "unavailable"
        values[name] = value if re.fullmatch(r"[0-9][0-9A-Za-z.+!_-]*", value) else "unavailable"
    return values


class _SourceChanged(Exception):
    """Internal signal; no source content or path is attached."""


def fail_reproducibility(result: QualityResult, state: str) -> None:
    result.reproducibility = state
    if result.status == "ok":
        result.status, result.failure = "error", "reproducibility_failure"


def verify_worker_sources(results: list[QualityResult], baseline: str, final: str) -> None:
    """Keep metrics, but disqualify all results when their source versions differ."""
    fingerprints = {r.source_fingerprint for r in results if r.source_fingerprint}
    mismatch = bool(fingerprints - {baseline}) or len(fingerprints) > 1
    for result in results:
        if baseline != final or result.reproducibility == "source_changed":
            fail_reproducibility(result, "source_changed")
        elif mismatch:
            fail_reproducibility(result, "fingerprint_mismatch")
        elif (result.reproducibility != "verified" or not result.source_fingerprint
              or result.source_fingerprint != result.source_fingerprint_end):
            fail_reproducibility(result, "unverified")


def sources_comparable(results: list[QualityResult]) -> bool:
    return (bool(results) and all(r.reproducibility == "verified" and r.source_fingerprint
                                 and r.source_fingerprint == r.source_fingerprint_end for r in results)
            and len({r.source_fingerprint for r in results}) == 1)


def run_quality_worker(settings: QualitySettings, progress: bool = True, reviewer=None) -> QualityResult:
    records = []
    fingerprint = None
    detected_change = False
    try:
        fingerprint = source_fingerprint()
        if settings.review_in_memory and sys.gettrace() is None:
            raise ValueError("In-memory grading requires an attached debugger")
        if settings.review_local and reviewer is None:
            raise ReviewStopped("review_unavailable")
        process_configuration(settings.precision, settings.revision)
        import torch
        torch.manual_seed(settings.seed)
        origin = monotonic()
        reviewer = review_in_memory if settings.review_in_memory else reviewer
        with use_model_cache(ModelCache()):
            for index, fixture in enumerate(fixtures(settings.pilot), 1):
                for track in (selection_track, drafting_track, reviewer_track, workflow_track):
                    if source_fingerprint() != fingerprint:
                        raise _SourceChanged()
                    if progress:
                        supervision.emit_progress(supervision.ProgressEvent(
                            precision=settings.precision, stage="measurement_start",
                            index=(index - 1) * 4 + (selection_track, drafting_track, reviewer_track, workflow_track).index(track) + 1,
                            elapsed_seconds=monotonic() - origin))
                    with redirect_stdout(_Discard()), redirect_stderr(_Discard()):
                        record = (track(fixture, reviewer) if track in (drafting_track, workflow_track)
                                  else track(fixture))
                    records.append(record)
                    if source_fingerprint() != fingerprint:
                        raise _SourceChanged()
                    if progress:
                        supervision.emit_progress(supervision.ProgressEvent(
                            precision=settings.precision, stage="measurement_done", index=len(records),
                            elapsed_seconds=monotonic() - origin))
        result = QualityResult(settings=settings, status="ok", records=records,
                               source_fingerprint=fingerprint, package_versions=package_versions(),
                               versions=supervision.runtime_versions())
    except Exception as exc:
        detected_change = isinstance(exc, _SourceChanged)
        failure = (exc.reason if isinstance(exc, ReviewStopped) else
                   "reproducibility_failure" if detected_change else
                   "quantization_backend_unavailable" if isinstance(exc, QuantizationUnavailableError)
                   else "gpu_out_of_memory" if type(exc).__name__ == "OutOfMemoryError" else "runtime_error")
        result = QualityResult(settings=settings, status="error", records=records, failure=failure,
                               source_fingerprint=fingerprint)
    try:
        result.source_fingerprint_end = source_fingerprint()
    except OSError:
        fail_reproducibility(result, "unverified")
        return result
    if fingerprint is None:
        fail_reproducibility(result, "unverified")
    elif detected_change or fingerprint != result.source_fingerprint_end:
        fail_reproducibility(result, "source_changed")
    else:
        result.reproducibility = "verified"
    return result


def run_quality_workers(script, settings: list[QualitySettings], timeout=600.0, progress=True, review_session=None):
    """Reuse the tested pipe drainer and kill/reap supervisor, with a separate schema."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive and finite")
    results = []
    try:
        baseline = source_fingerprint()
    except OSError:
        return [QualityResult(settings=s, status="error", failure="reproducibility_failure") for s in settings]
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONIOENCODING": "utf-8", "PDF_QA_TRACE": "0", "PDF_QA_TIMING": "0"}
    for setting in settings:
        if review_session is not None and review_session.stopped:
            break
        origin = monotonic()
        if progress:
            supervision.emit_progress(supervision.ProgressEvent(
                precision=setting.precision, stage="worker_start", elapsed_seconds=0.0))
        try:
            payload = setting.model_dump_json()
            if setting.review_local:
                if review_session is None:
                    raise ValueError("Review server unavailable")
                import json
                channel = review_session.begin_worker(setting.precision, setting.pilot)
                payload = json.dumps({"settings": setting.model_dump(), "review_channel": channel.model_dump()})
            child = supervision._run_worker(
                [sys.executable, "-B", str(script), "--worker"],
                input=payload, env=environment, timeout=timeout,
                precision=setting.precision, progress=progress)
            if child.returncode != 0:
                result = QualityResult(settings=setting, status="error", failure="worker_failed")
            else:
                try:
                    result = QualityResult.model_validate_json(child.stdout)
                    if result.settings != setting:
                        raise ValueError("Configuration mismatch")
                    expected = {(f.id, t) for f in fixtures(setting.pilot)
                                for t in ("selection", "drafting", "reviewer", "workflow")}
                    keys = [(r.fixture_id, r.track) for r in result.records]
                    if len(keys) != len(set(keys)) or not set(keys) <= expected:
                        raise ValueError("Invalid record identities")
                    if result.status == "ok" and set(keys) != expected:
                        raise ValueError("Incomplete results")
                    lookup = {f.id: f for f in fixtures(setting.pilot)}
                    for record in result.records:
                        fixture = lookup[record.fixture_id]
                        refs = record.citations + [r for r in (record.raw_selected, record.selected) if r]
                        refs += [ref for entry in record.attempt_records
                                 for ref in (entry.raw_selected, entry.selected) if ref]
                        for ref in refs:
                            passage = next((p for p in fixture.passages if p.identity == ref.identity), None)
                            if passage is None or (ref.page, ref.chunk) != (passage.page, passage.chunk):
                                raise ValueError("Citation metadata mismatch")
                        if record.track == "reviewer" and (
                            record.expected_support != fixture.expected_support
                            or record.label_agreement != review_label_matches(record, fixture)
                        ):
                            raise ValueError("Independent label mismatch")
                except ValueError:
                    result = QualityResult(settings=setting, status="error", failure="worker_protocol_error")
        except subprocess.TimeoutExpired:
            result = QualityResult(settings=setting, status="error", failure="worker_timeout")
        except OSError:
            result = QualityResult(settings=setting, status="error", failure="worker_failed")
        except ValueError:
            result = QualityResult(settings=setting, status="error", failure="review_unavailable")
        finally:
            if review_session is not None:
                review_session.end_worker()
        results.append(result)
        if progress:
            supervision.emit_progress(supervision.ProgressEvent(
                precision=setting.precision,
                stage="worker_timeout" if result.failure == "worker_timeout" else "worker_done",
                elapsed_seconds=monotonic() - origin))
        if setting.review_local and result.status == "error":
            break
    try:
        verify_worker_sources(results, baseline, source_fingerprint())
    except OSError:
        for result in results:
            fail_reproducibility(result, "unverified")
    return results
