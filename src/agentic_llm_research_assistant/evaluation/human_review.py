"""One ephemeral synthetic review item, authenticated worker IPC, and labels only.

ReviewRequest is an IPC object, never a benchmark result. Content is sent over
loopback HTTP, not subprocess stdout/stderr, argv, environment, or a file.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
from time import monotonic
from typing import Annotated, Literal

import httpx
from pydantic import Field, StringConstraints

from agentic_llm_research_assistant.evaluation.inference_benchmark import StrictRecord
from agentic_llm_research_assistant.evaluation.quality_fixtures import FixtureID, PassageID, fixtures

Action = Literal["CORRECT", "INCORRECT", "ABSTENTION_CORRECT", "ABSTENTION_INCORRECT",
                 "CONTRADICTION", "MISSING_CONDITION", "UNSUPPORTED_ADDITION", "AMBIGUOUS", "SKIP", "CANCEL"]
Verdict = Literal["SUPPORTED", "UNSUPPORTED", "UNCERTAIN", "MALFORMED", "ERROR", "NOT_RUN"]
Secret = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
StartupCode = Literal["review_credentials_invalid", "review_session_initialization_failed",
                      "review_container_validation_failed", "review_bind_failed",
                      "review_server_start_failed", "review_readiness_timeout"]


class ReviewStartupError(ValueError):
    """Only an allowlisted category crosses startup error boundaries."""

    def __init__(self, code: StartupCode):
        if code not in {"review_credentials_invalid", "review_session_initialization_failed",
                        "review_container_validation_failed", "review_bind_failed",
                        "review_server_start_failed", "review_readiness_timeout"}:
            raise ValueError("Invalid startup category")
        self.code = code
        super().__init__(code)


def validate_review_credentials(passphrase: str, confirmation: str) -> None:
    if (not isinstance(passphrase, str) or not isinstance(confirmation, str)
            or not 16 <= len(passphrase) <= 256 or passphrase != confirmation):
        raise ReviewStartupError("review_credentials_invalid")


class ReviewStopped(Exception):
    def __init__(self, reason: Literal["review_cancelled", "review_timeout", "review_unavailable"]):
        self.reason = reason
        super().__init__(reason)


class ReviewRejected(Exception):
    """Invalid IPC or stale submission; no request content is attached."""


class ReviewCitation(StrictRecord):
    identity: PassageID
    source_id: Annotated[str, StringConstraints(pattern=r"^S[1-9][0-9]*$")]
    filename: Literal["synthetic.pdf"] = "synthetic.pdf"
    page: int = Field(gt=0)
    chunk: int = Field(gt=0)


class ReviewRequest(StrictRecord):
    fixture_id: FixtureID
    precision: Literal["fp16", "int8", "nf4"]
    track: Literal["drafting", "workflow"]
    attempt: int | None = Field(default=None, ge=1, le=2)
    outcome: Literal["answer", "abstained"]
    answer: str = Field(max_length=20000, repr=False)
    citations: list[ReviewCitation] = Field(default_factory=list, max_length=3)
    selected: ReviewCitation | None = None
    verdict: Verdict = "NOT_RUN"


class WorkerChannel(StrictRecord):
    port: int = Field(ge=1024, le=65535)
    key: Secret = Field(repr=False)
    idle_timeout: int = Field(ge=1, le=3600)


class GradeSubmission(StrictRecord):
    nonce: Secret
    action: Action


def mapped_grade(action: Action, outcome: str) -> str:
    if action.startswith("ABSTENTION_") and outcome != "abstained":
        raise ReviewRejected()
    if action == "ABSTENTION_CORRECT":
        return "CORRECT"
    if action == "ABSTENTION_INCORRECT":
        return "INCORRECT"
    return "UNGRADED" if action in {"SKIP", "CANCEL"} else action


class ReviewSession:
    """Controller-owned mailbox. Only one item can be in flight at a time."""

    def __init__(self, passphrase: str, port: int, idle_timeout: int = 600):
        validate_review_credentials(passphrase, passphrase)
        if not 1024 <= port <= 65535 or not 1 <= idle_timeout <= 3600:
            raise ReviewStartupError("review_session_initialization_failed")
        self.port, self.idle_timeout = port, idle_timeout
        self._salt = secrets.token_bytes(32)
        try:
            self._password = hashlib.scrypt(passphrase.encode(), salt=self._salt, n=16384, r=8, p=1)
        except Exception:
            raise ReviewStartupError("review_session_initialization_failed") from None
        self._condition = threading.Condition()
        self._pending: ReviewRequest | None = None
        self._nonce = None
        self._decision = None
        self._waiting = False
        self._worker_key = None
        self._precision = None
        self._pilot = False
        self.stopped: str | None = None
        self.anonymous_cookie = secrets.token_hex(32)
        self.anonymous_csrf = secrets.token_hex(32)
        self.session_cookie = secrets.token_hex(32)
        self.csrf = secrets.token_hex(32)
        self._login_attempts = 0
        self._authenticated = False

    def login(self, passphrase: str) -> bool:
        with self._condition:
            if self._login_attempts >= 5 or len(passphrase) > 256:
                return False
            self._login_attempts += 1
            candidate = hashlib.scrypt(passphrase.encode(), salt=self._salt, n=16384, r=8, p=1)
            if not hmac.compare_digest(candidate, self._password):
                return False
            self._authenticated = True
            return True

    def authenticated(self, cookie: str | None) -> bool:
        return bool(self._authenticated and cookie and hmac.compare_digest(cookie, self.session_cookie))

    def begin_worker(self, precision: str, pilot: bool) -> WorkerChannel:
        with self._condition:
            if self.stopped or self._waiting or self._worker_key is not None:
                raise ReviewRejected()
            self._worker_key = secrets.token_hex(32)
            self._precision, self._pilot = precision, pilot
            return WorkerChannel(port=self.port, key=self._worker_key, idle_timeout=self.idle_timeout)

    def end_worker(self) -> None:
        with self._condition:
            self._worker_key = None
            self._pending = None
            self._nonce = None
            if self._waiting and self._decision is None:
                self._decision = {"action": "CANCEL", "reason": "review_unavailable"}
            self._condition.notify_all()

    def review(self, item: ReviewRequest, key: str) -> dict:
        with self._condition:
            if not self._worker_key or not hmac.compare_digest(key, self._worker_key):
                raise ReviewRejected()
            if self.stopped:
                raise ReviewStopped(self.stopped)
            lookup = {f.id: f for f in fixtures(self._pilot)}
            fixture = lookup.get(item.fixture_id)
            if fixture is None or item.precision != self._precision or self._waiting:
                raise ReviewRejected()
            for ref in item.citations + ([item.selected] if item.selected else []):
                if not any(p.identity == ref.identity and (p.page, p.chunk) == (ref.page, ref.chunk)
                           for p in fixture.passages):
                    raise ReviewRejected()
            self._pending, self._nonce = item, secrets.token_hex(32)
            self._decision, self._waiting = None, True
            deadline = monotonic() + self.idle_timeout
            try:
                while self._decision is None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        self.stopped = "review_timeout"
                        raise ReviewStopped("review_timeout")
                    self._condition.wait(remaining)
                return self._decision
            finally:
                self._pending, self._nonce, self._decision = None, None, None
                self._waiting = False
                self._condition.notify_all()

    def current(self) -> dict:
        with self._condition:
            if self._pending is None:
                return {"state": "stopped" if self.stopped else "waiting"}
            item = self._pending
            fixture = next(f for f in fixtures(self._pilot) if f.id == item.fixture_id)
            # Explicit construction excludes the model verdict before submission.
            return {"state": "review", "nonce": self._nonce, "precision": item.precision,
                    "fixture_id": item.fixture_id, "track": item.track, "attempt": item.attempt,
                    "outcome": item.outcome, "question": fixture.question,
                    "selected": item.selected.model_dump() if item.selected else None,
                    "evidence": [{"identity": p.identity, "filename": "synthetic.pdf",
                                  "page": p.page, "chunk": p.chunk, "text": p.text}
                                 for p in fixture.passages],
                    "required": fixture.required, "prohibited": fixture.prohibited,
                    "answer": item.answer, "citations": [r.model_dump() for r in item.citations]}

    def submit(self, submission: GradeSubmission) -> dict:
        with self._condition:
            if self._pending is None or self._nonce is None or not hmac.compare_digest(submission.nonce, self._nonce):
                raise ReviewRejected()
            grade = mapped_grade(submission.action, self._pending.outcome)
            # Acknowledgement retains labels only; erase the item immediately.
            acknowledgement = {"grade": grade, "verdict": self._pending.verdict}
            self._pending, self._nonce = None, None
            if submission.action == "CANCEL":
                self.stopped = "review_cancelled"
            self._decision = {"action": submission.action, "grade": grade, "reason": self.stopped}
            self._condition.notify_all()
            return acknowledgement

    def close(self) -> None:
        self.end_worker()
        self._password = b""
        self._authenticated = False


class WorkerReviewer:
    """Only this private channel transfers raw answers; metrics never contain it."""

    def __init__(self, channel: WorkerChannel, precision: str, client=None):
        self.channel, self.precision = channel, precision
        self.client = client or httpx.Client(trust_env=False)

    def review(self, record, fixture, text: str) -> str:
        selected = (record.attempt_records[-1].selected if record.attempt_records else
                    None)
        if record.track == "drafting" and fixture.oracle is not None:
            passage = next(p for p in fixture.passages if p.identity == fixture.oracle)
            selected = ReviewCitation(identity=passage.identity, source_id="S1", page=passage.page, chunk=passage.chunk)
        item = ReviewRequest(fixture_id=fixture.id, precision=self.precision, track=record.track,
                             attempt=record.attempts or None,
                             outcome="abstained" if record.outcome == "abstained" else "answer",
                             answer=text, citations=[ReviewCitation(**ref.model_dump()) for ref in record.citations],
                             selected=ReviewCitation(**selected.model_dump()) if selected else None,
                             verdict=record.verdict)
        try:
            response = self.client.post(f"http://127.0.0.1:{self.channel.port}/worker/review",
                                        headers={"X-Worker-Key": self.channel.key},
                                        content=item.model_dump_json(),
                                        timeout=self.channel.idle_timeout + 10)
            if response.status_code != 200:
                raise ReviewStopped("review_unavailable")
            decision = response.json()
            if decision.get("reason"):
                raise ReviewStopped(decision["reason"] if decision["reason"] in {
                    "review_cancelled", "review_timeout"} else "review_unavailable")
            return mapped_grade(GradeSubmission(nonce="0" * 64, action=decision["action"]).action, item.outcome)
        except ReviewStopped:
            raise
        except Exception:
            raise ReviewStopped("review_unavailable") from None

    def close(self):
        self.client.close()
