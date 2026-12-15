"""Synthetic-only review flow, real ASGI routes, fake workers, and no GPU calls."""

import io
import json
import threading
import time
import types
import unittest
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from unittest.mock import Mock

from fastapi.testclient import TestClient

from agentic_llm_research_assistant.evaluation import answer_quality as quality
from agentic_llm_research_assistant.evaluation.human_review import (
    GradeSubmission, ReviewRejected, ReviewRequest, ReviewSession, ReviewStopped, WorkerReviewer, mapped_grade,
)
from agentic_llm_research_assistant.evaluation.review_server import COOKIE, create_review_app, running_review_server
from agentic_llm_research_assistant.evaluation.quality_fixtures import fixtures


class HumanReviewTests(unittest.TestCase):
    def setUp(self):
        self.session = ReviewSession("temporary-test-passphrase", 8765, 2)
        self.client = TestClient(create_review_app(self.session), base_url="http://127.0.0.1:8765")
        self.addCleanup(self.client.close)
        self.addCleanup(self.session.close)
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.executor.shutdown, wait=True)

    def sign_in(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        response = self.client.post("/login", json={"passphrase": "temporary-test-passphrase"},
            headers={"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": self.session.anonymous_csrf})
        self.assertEqual(response.status_code, 200)

    def request(self, **changes):
        return ReviewRequest(fixture_id="conditional", precision="fp16", track="drafting",
                             outcome="answer", answer="SYNTHETIC_PRIVATE_ANSWER <script>alert(1)</script>",
                             verdict="SUPPORTED", **changes)

    def start_item(self, item=None):
        channel = self.session.begin_worker("fp16", True)
        future = self.executor.submit(self.session.review, item or self.request(), channel.key)
        for _ in range(100):
            if self.session.current()["state"] == "review":
                return future, self.session.current()
            time.sleep(.005)
        self.fail("Fake worker did not publish its review item")

    def grade(self, item, action, **headers):
        return self.client.post("/grade", json={"nonce": item["nonce"], "action": action},
            headers={"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": self.session.csrf, **headers})

    def test_complete_worker_browser_flow_hides_verdict_and_cleans_memory(self):
        self.sign_in()
        channel = self.session.begin_worker("nf4", True)
        fixture = next(f for f in fixtures() if f.id == "conditional")
        record = quality.StageRecord(fixture_id=fixture.id, track="workflow", outcome="answered", attempts=2,
                                     verdict="SUPPORTED", citation="valid", citations=[
            quality.evidence_ref(fixture, "S1", fixture.passages[0].as_chunk())])
        reviewer = WorkerReviewer(channel, "nf4", client=self.client)
        future = self.executor.submit(reviewer.review, record, fixture, "SYNTHETIC_PRIVATE_ANSWER")
        for _ in range(100):
            response = self.client.get("/item")
            if response.json().get("state") == "review":
                break
            time.sleep(.005)
        item = response.json()
        self.assertEqual((item["precision"], item["fixture_id"], item["track"], item["attempt"]),
                         ("nf4", "conditional", "workflow", 2))
        self.assertNotIn("verdict", item)
        self.assertIn("question", item)
        self.assertIn("required", item)
        self.assertIn("prohibited", item)
        self.assertEqual(item["citations"][0]["identity"], "p1")
        response = self.grade(item, "CORRECT")
        self.assertEqual(response.json(), {"grade": "CORRECT", "verdict": "SUPPORTED"})
        self.assertEqual(future.result(timeout=2), "CORRECT")
        self.assertIsNone(self.session._pending)
        self.assertNotIn("SYNTHETIC_PRIVATE", json.dumps(self.session.current()))
        self.assertNotIn("SYNTHETIC_PRIVATE", record.model_dump_json())

    def test_all_actions_and_abstention_mapping(self):
        expected = {"CORRECT": "CORRECT", "INCORRECT": "INCORRECT", "SKIP": "UNGRADED", "CANCEL": "UNGRADED",
                    "ABSTENTION_CORRECT": "CORRECT", "ABSTENTION_INCORRECT": "INCORRECT",
                    "CONTRADICTION": "CONTRADICTION", "MISSING_CONDITION": "MISSING_CONDITION",
                    "UNSUPPORTED_ADDITION": "UNSUPPORTED_ADDITION", "AMBIGUOUS": "AMBIGUOUS"}
        for action, grade in expected.items():
            self.assertEqual(mapped_grade(action, "abstained"), grade)
        with self.assertRaises(ReviewRejected):
            mapped_grade("ABSTENTION_CORRECT", "answer")
        with self.assertRaises(ValueError):
            GradeSubmission(nonce="0" * 64, action="DEFAULT")

    def test_explicit_abstention_actions_complete_browser_flow(self):
        self.sign_in()
        for action, expected in (("ABSTENTION_CORRECT", "CORRECT"), ("ABSTENTION_INCORRECT", "INCORRECT")):
            future, item = self.start_item(self.request().model_copy(update={"outcome": "abstained"}))
            response = self.grade(item, action)
            self.assertEqual(response.json()["grade"], expected)
            self.assertEqual(future.result(timeout=2)["grade"], expected)
            self.session.end_worker()

    def test_skip_is_ungraded_and_duplicate_or_stale_nonce_rejected(self):
        self.sign_in()
        future, item = self.start_item()
        stale = {**item, "nonce": "0" * 64}
        self.assertEqual(self.grade(stale, "CORRECT").status_code, 409)
        self.assertEqual(self.grade(item, "SKIP").json()["grade"], "UNGRADED")
        self.assertEqual(future.result(timeout=2)["grade"], "UNGRADED")
        self.assertEqual(self.grade(item, "CORRECT").status_code, 409)

    def test_cancel_stops_session_and_releases_waiter(self):
        self.sign_in()
        future, item = self.start_item()
        self.grade(item, "CANCEL")
        self.assertEqual(future.result(timeout=2)["reason"], "review_cancelled")
        self.assertIsNone(self.session._pending)
        with self.assertRaises(ReviewRejected):
            self.session.begin_worker("int8", True)

    def test_idle_timeout_and_disconnection_cleanup(self):
        self.session.idle_timeout = 1
        future, item = self.start_item()
        with self.assertRaises(ReviewStopped) as caught:
            future.result(timeout=2)
        self.assertEqual(caught.exception.reason, "review_timeout")
        self.assertIsNone(self.session._pending)
        self.assertEqual(self.session.current()["state"], "stopped")

    def test_worker_exit_clears_active_item(self):
        future, _ = self.start_item()
        self.session.end_worker()
        self.assertEqual(future.result(timeout=2)["reason"], "review_unavailable")
        self.assertIsNone(self.session._pending)

    def test_authentication_is_required_even_on_localhost(self):
        self.assertEqual(self.client.get("/item").status_code, 403)
        self.client.get("/")
        response = self.client.post("/login", json={"passphrase": "incorrect"}, headers={
            "Origin": "http://127.0.0.1:8765", "X-CSRF-Token": self.session.anonymous_csrf})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.get("/item").status_code, 403)

    def test_login_requires_origin_csrf_and_has_bounded_attempts(self):
        self.client.get("/")
        self.assertEqual(self.client.post("/login", json={"passphrase": "temporary-test-passphrase"}).status_code, 403)
        headers = {"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": self.session.anonymous_csrf}
        for _ in range(5):
            self.assertEqual(self.client.post("/login", json={"passphrase": "incorrect"}, headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/login", json={"passphrase": "temporary-test-passphrase"}, headers=headers).status_code, 403)

    def test_password_echo_fallback_is_rejected_before_server_or_workers(self):
        import getpass
        import warnings
        path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_answer_quality.py"
        spec = importlib.util.spec_from_file_location("review_no_echo_cli", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = [str(path), "--review-local", "--revision", "a" * 40, "--code-version", "b" * 40,
                "--image-id", "sha256:" + "c" * 64, "--confirm-exclusive-gpu"]
        def warning(*args):
            warnings.warn("Cannot disable echo", getpass.GetPassWarning)
        with patch("sys.argv", args), patch("sys.stdin.isatty", return_value=True), \
                patch.object(getpass, "getpass", side_effect=warning), \
                patch.object(quality, "run_quality_workers") as workers, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(module.main(), 2)
        workers.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())["error_code"], "review_credentials_invalid")

    def test_host_origin_csrf_and_cookie_validation(self):
        self.sign_in()
        future, item = self.start_item()
        for headers in ({"Host": "attacker.invalid"}, {"Origin": "http://attacker.invalid"},
                        {"X-CSRF-Token": "invalid"}, {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.grade(item, "CORRECT", **headers).status_code, 403)
        cookie = self.client.cookies.get(COOKIE)
        self.client.cookies.clear()
        self.assertEqual(self.grade(item, "CORRECT").status_code, 403)
        self.client.cookies.set(COOKIE, cookie)
        self.assertEqual(self.grade(item, "SKIP").status_code, 200)
        future.result(timeout=2)

    def test_html_uses_text_nodes_no_inline_content_and_restrictive_headers(self):
        self.sign_in()
        future, item = self.start_item()
        page = self.client.get("/")
        self.assertNotIn("SYNTHETIC_PRIVATE", page.text)
        self.assertNotIn("innerHTML", page.text)
        self.assertIn("textContent", page.text)
        self.assertIn("'X-CSRF-Token':csrf", page.text)
        self.assertNotIn("__CSRF_TOKEN__", page.text)
        self.assertNotIn("__CSP_NONCE__", page.text)
        self.assertNotIn("localStorage", page.text)
        self.assertNotIn("sessionStorage", page.text)
        self.assertNotIn("selected=", page.text)
        for response in (page, self.client.get("/item")):
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual(response.headers["x-frame-options"], "DENY")
            self.assertIn("default-src 'none'", response.headers["content-security-policy"])
            self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])
        self.grade(item, "SKIP")
        future.result(timeout=2)

    def test_invalid_bodies_do_not_echo_content_or_log_answers(self):
        self.sign_in()
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err, self.assertNoLogs(level="WARNING"):
            response = self.client.post("/grade", content='{"answer":"SYNTHETIC_PRIVATE"}', headers={
                "Origin": "http://127.0.0.1:8765", "X-CSRF-Token": self.session.csrf})
        self.assertNotIn("SYNTHETIC_PRIVATE", response.text + out.getvalue() + err.getvalue())
        self.assertEqual(response.status_code, 409)

    def test_worker_key_precision_fixture_and_single_item_validation(self):
        channel = self.session.begin_worker("fp16", True)
        for item in (self.request().model_copy(update={"precision": "int8"}),
                     self.request().model_copy(update={"fixture_id": "negated"})):
            with self.assertRaises(ReviewRejected):
                self.session.review(item, channel.key)
        response = self.client.post("/worker/review", content=self.request().model_dump_json(),
                                    headers={"X-Worker-Key": "invalid"})
        self.assertEqual(response.status_code, 409)
        self.session.end_worker()
        future, item = self.start_item()
        with self.assertRaises(ReviewRejected):
            self.session.review(self.request(), self.session._worker_key)
        self.session.submit(GradeSubmission(nonce=item["nonce"], action="SKIP"))
        future.result(timeout=2)

    def settings(self, precision):
        return quality.QualitySettings(precision=precision, revision="a" * 40, code_version="b" * 40,
            image_id="sha256:" + "c" * 64, pilot=True, review_local=True)

    def test_serial_controller_reuses_server_and_cancellation_preserves_completed_metadata(self):
        calls = []
        fingerprint = "d" * 64
        def fake_worker(command, **kwargs):
            payload = json.loads(kwargs["input"])
            setting = quality.QualitySettings.model_validate(payload["settings"])
            calls.append(setting.precision)
            self.assertEqual(self.session._precision, setting.precision)
            self.assertNotIn("answer", payload)
            status = "error"
            failure = "runtime_error" if len(calls) == 1 else "review_cancelled"
            # Keep the first partial result, then cancel. Never start NF4.
            if len(calls) == 2:
                self.session.stopped = "review_cancelled"
            record = quality.StageRecord(fixture_id="definition", track="selection", outcome="none")
            result = quality.QualityResult(settings=setting, status=status, failure=failure, records=[record],
                source_fingerprint=fingerprint, source_fingerprint_end=fingerprint, reproducibility="verified")
            return types.SimpleNamespace(returncode=0, stdout=result.model_dump_json())
        with patch.object(quality, "source_fingerprint", return_value=fingerprint), \
                patch.object(quality.supervision, "_run_worker", side_effect=fake_worker):
            results = quality.run_quality_workers(Path("fake"), [self.settings(m) for m in ("fp16", "int8", "nf4")],
                                                 progress=False, review_session=self.session)
        # A worker failure must stop later review workers immediately.
        self.assertEqual(calls, ["fp16"])
        self.assertEqual(results[0].failure, "runtime_error")
        self.assertEqual(len(results[0].records), 1)
        self.assertIsNone(self.session._worker_key)

    def complete_result(self, setting, fingerprint):
        records = []
        for fixture in fixtures(True):
            refs = ([quality.evidence_ref(fixture, "S1", fixture.chunks((fixture.acceptable[0],))[0])]
                    if fixture.acceptable else [])
            answered = fixture.expected_final == "answered"
            records.append(quality.StageRecord(fixture_id=fixture.id, track="selection",
                outcome="selected" if refs else "none", selected=refs[0] if refs else None,
                selection_correct=True))
            for track in ("drafting", "workflow"):
                records.append(quality.StageRecord(fixture_id=fixture.id, track=track,
                    outcome="answered" if answered else "abstained", citation="valid" if answered else "none",
                    citations=refs, grade="CORRECT"))
            record = quality.StageRecord(fixture_id=fixture.id, track="reviewer", outcome="answered",
                expected_support=fixture.expected_support,
                verdict=fixture.expected_support if fixture.expected_support in {"SUPPORTED", "UNSUPPORTED"} else "NOT_RUN",
                citation="invalid" if fixture.expected_support == "CITATION_REJECTED" else "valid",
                failure="citation_rejected" if fixture.expected_support == "CITATION_REJECTED" else "none")
            record.label_agreement = quality.review_label_matches(record, fixture)
            records.append(record)
        return quality.QualityResult(settings=setting, status="ok", records=records,
            source_fingerprint=fingerprint, source_fingerprint_end=fingerprint, reproducibility="verified")

    def test_three_serial_workers_share_controller_and_keys_rotate(self):
        settings = [self.settings(m) for m in ("fp16", "int8", "nf4")]
        keys = []
        def fake_worker(command, **kwargs):
            payload = json.loads(kwargs["input"])
            setting = quality.QualitySettings.model_validate(payload["settings"])
            keys.append(payload["review_channel"]["key"])
            self.assertEqual(self.session._precision, setting.precision)
            result = self.complete_result(setting, "d" * 64)
            return types.SimpleNamespace(returncode=0, stdout=result.model_dump_json())
        with patch.object(quality, "source_fingerprint", return_value="d" * 64), \
                patch.object(quality.supervision, "_run_worker", side_effect=fake_worker):
            results = quality.run_quality_workers(Path("fake"), settings, progress=False, review_session=self.session)
        self.assertEqual([r.settings.precision for r in results], ["fp16", "int8", "nf4"])
        self.assertEqual(len(set(keys)), 3)
        self.assertTrue(quality.sources_comparable(results))
        self.assertTrue(all(not g.failed and not g.ungraded for r in results for g in quality.acceptance_gates(r)))
        self.assertTrue(all(key not in str([r.model_dump() for r in results]) for key in keys))

    def test_cancel_after_success_preserves_first_worker_and_stops_nf4(self):
        def fake_worker(command, **kwargs):
            payload = json.loads(kwargs["input"])
            setting = quality.QualitySettings.model_validate(payload["settings"])
            result = self.complete_result(setting, "d" * 64)
            if setting.precision == "int8":
                self.session.stopped = "review_cancelled"
                result.status, result.failure = "error", "review_cancelled"
                result.records = result.records[:1]
            return types.SimpleNamespace(returncode=0, stdout=result.model_dump_json())
        with patch.object(quality, "source_fingerprint", return_value="d" * 64), \
                patch.object(quality.supervision, "_run_worker", side_effect=fake_worker) as run:
            results = quality.run_quality_workers(Path("fake"), [self.settings(m) for m in ("fp16", "int8", "nf4")],
                progress=False, review_session=self.session)
        self.assertEqual(run.call_count, 2)
        self.assertEqual((len(results[0].records), len(results[1].records)), (24, 1))
        self.assertEqual(results[0].status, "ok")

    def test_worker_deadline_clears_item_and_stops_further_workers(self):
        pending = []
        def fake_worker(command, **kwargs):
            key = json.loads(kwargs["input"])["review_channel"]["key"]
            pending.append(self.executor.submit(self.session.review, self.request(), key))
            for _ in range(100):
                if self.session.current()["state"] == "review":
                    break
                time.sleep(.005)
            raise quality.subprocess.TimeoutExpired("fake", 1)
        with patch.object(quality.supervision, "_run_worker", side_effect=fake_worker) as run:
            results = quality.run_quality_workers(Path("fake"), [self.settings(m) for m in ("fp16", "int8")],
                timeout=1, progress=False, review_session=self.session)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(results[0].failure, "worker_timeout")
        self.assertEqual(pending[0].result(timeout=2)["reason"], "review_unavailable")
        self.assertIsNone(self.session._pending)

    def test_workflow_abstentions_are_reviewed_and_skip_remains_pending(self):
        fixture = next(f for f in fixtures() if f.id == "missing_fact")
        seen = []
        def reviewer(f, text):
            seen.append((f.id, text))
            return "UNGRADED"
        from agentic_llm_research_assistant.models.generation import GenerationResult
        with patch.object(quality.generation, "generate_chat", side_effect=[
                GenerationResult("NONE", "fake", "cpu"), GenerationResult("NONE", "fake", "cpu")]):
            record = quality.workflow_track(fixture, reviewer)
        self.assertEqual(len(seen), 1)
        result = quality.QualityResult(settings=self.settings("fp16"), status="ok", records=[record])
        gate = next(g for g in quality.acceptance_gates(result) if g.name == "workflow_quality")
        self.assertEqual((gate.passed, gate.ungraded), (0, 1))

    def test_server_binding_and_logging_configuration_are_explicit(self):
        for container_bind, host in ((False, "127.0.0.1"), (True, "0.0.0.0")):
            session = ReviewSession("temporary-test-passphrase", 8765)
            server = types.SimpleNamespace(started=True, should_exit=False, run=Mock())
            with patch("socket.socket") as socket_factory, patch("uvicorn.Config") as config, \
                    patch("uvicorn.Server", return_value=server), patch("threading.Thread"), \
                    patch.object(Path, "is_file", return_value=True):
                with running_review_server(session, container_bind=container_bind):
                    pass
            socket_factory.return_value.bind.assert_called_once_with((host, 8765))
            self.assertFalse(config.call_args.kwargs["access_log"])
            self.assertTrue(all("quiet" in value["handlers"] for value in
                config.call_args.kwargs["log_config"]["loggers"].values()))

    def test_worker_transport_error_is_safe(self):
        channel = self.session.begin_worker("fp16", True)
        reviewer = WorkerReviewer(channel, "fp16", client=Mock())
        reviewer.client.post.side_effect = RuntimeError("SYNTHETIC_PRIVATE")
        fixture = next(f for f in fixtures() if f.id == "conditional")
        record = quality.StageRecord(fixture_id=fixture.id, track="drafting", outcome="drafted")
        with self.assertRaises(ReviewStopped) as caught:
            reviewer.review(record, fixture, "SYNTHETIC_PRIVATE")
        self.assertEqual(str(caught.exception), "review_unavailable")

    def test_cli_refuses_noninteractive_review_and_blocks_partial_comparison(self):
        path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_answer_quality.py"
        spec = importlib.util.spec_from_file_location("review_quality_cli", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = [str(path), "--revision", "a" * 40, "--code-version", "b" * 40,
                "--image-id", "sha256:" + "c" * 64, "--pilot", "--confirm-exclusive-gpu"]
        with patch("sys.argv", args + ["--review-local"]), patch("sys.stdin.isatty", return_value=False), \
                patch.object(quality, "run_quality_workers") as workers, redirect_stdout(io.StringIO()):
            self.assertEqual(module.main(), 2)
        workers.assert_not_called()
        result = self.complete_result(self.settings("fp16"), "d" * 64)
        with patch("sys.argv", args), patch.object(quality, "run_quality_workers", return_value=[result]), \
                redirect_stdout(io.StringIO()) as output:
            module.main()
        self.assertEqual(json.loads(output.getvalue())["relative_comparison"], "BLOCKED")

    def test_review_compose_is_isolated_private_and_read_only(self):
        import yaml
        root = Path(__file__).resolve().parents[1]
        configuration = yaml.safe_load((root / "compose.quality-review.yaml").read_text())
        service = configuration["services"]["review"]
        self.assertEqual(set(configuration["services"]), {"review", "gateway"})
        self.assertNotIn("build", service)
        self.assertNotIn("ports", service)
        self.assertEqual(configuration["services"]["gateway"]["ports"], ["127.0.0.1:8765:8765"])
        self.assertEqual(service["pull_policy"], "never")
        self.assertTrue(configuration["networks"]["review_only"]["internal"])
        self.assertTrue(configuration["volumes"]["model_cache"]["external"])
        self.assertEqual(service["environment"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(service["logging"]["driver"], "none")
        self.assertTrue(service["tty"])
        self.assertTrue(all(v["read_only"] for v in service["volumes"]))
        self.assertEqual({v["target"] for v in service["volumes"]}, {"/app/src", "/app/scripts", "/app/hf_cache"})
        self.assertFalse(any(name in str(service) for name in ("5678", "debugpy", ".env", ".venv", "./data")))

    def test_container_bind_is_rejected_outside_docker(self):
        with patch.object(Path, "is_file", return_value=False):
            with self.assertRaises(ValueError):
                with running_review_server(self.session, container_bind=True):
                    self.fail("Must reject before binding")


if __name__ == "__main__":
    unittest.main()
