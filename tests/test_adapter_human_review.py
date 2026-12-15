"""Synthetic-only secure UI and serial fake-worker review. No real browser/GPU/Docker."""
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import types
import unittest
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from agentic_llm_research_assistant.evaluation import adapter_review as ar
from agentic_llm_research_assistant.evaluation.human_review import ReviewRejected, ReviewStopped, ReviewStartupError
from agentic_llm_research_assistant.finetuning import experiment as ex, comparison as cmp
from test_browser_smoke import rendered_config

SCRIPT = ex.ROOT / "scripts/review_adapter.py"
spec = importlib.util.spec_from_file_location("adapter_review_cli", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def rendered_review():
    c = rendered_config()
    service = c["services"]["review"]
    service["command"] = ar.COMMAND
    service["environment"].update(HF_HOME="/app/hf_cache")
    service["environment"].pop("CUDA_VISIBLE_DEVICES")
    service["environment"].pop("NVIDIA_VISIBLE_DEVICES")
    service["deploy"] = {"resources": {"reservations": {"devices": [{"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}]}}}
    service["volumes"] += [dict(type="volume", source="model_cache", target="/app/hf_cache", read_only=True)]
    for target, source, readonly in (
        ("/app/compose.adapter-review.yaml", ex.ROOT / "compose.adapter-review.yaml", True),
        ("/app/adapters/final", ex.ROOT / "adapters/task19-test/final", True),
        ("/app/prior-comparison.json", ex.ROOT / "outputs/prior/comparison.json", True),
        ("/app/outputs", ex.ROOT / ("outputs/adapter-human-review-" + "a"*32), False),
    ):
        service["volumes"].append(dict(type="bind", source=str(source), target=target,
                                       read_only=readonly, bind={"create_host_path": False}))
    c["volumes"] = {"model_cache": {"external": True, "name": "pdf-research-assistant_model_cache"}}
    for name in ("review", "gateway"):
        c["services"][name]["image"] = ar.IMAGE
    return c


class AdapterHumanReviewTests(unittest.TestCase):
    def test_fingerprint_compose_input_is_mounted_readonly_at_its_exact_path(self):
        import yaml
        override = yaml.safe_load((ex.ROOT / "compose.adapter-review.yaml").read_text())
        mounts = override["services"]["review"]["volumes"]
        mounted = next(m for m in mounts if m["target"] == "/app/compose.adapter-review.yaml")
        self.assertEqual(mounted, dict(type="bind", source="./compose.adapter-review.yaml",
                                      target="/app/compose.adapter-review.yaml", read_only=True,
                                      bind={"create_host_path": False}))
        original = Path.read_bytes
        reads = []
        def read(path):
            reads.append(path.resolve())
            return original(path)
        with patch.object(Path, "read_bytes", read):
            self.assertRegex(ar.review_fingerprint(), r"^[a-f0-9]{64}$")
        self.assertIn((ex.ROOT / mounted["source"]).resolve(), reads)

    def test_compose_fingerprint_mount_is_required_and_cannot_be_redirected_or_writable(self):
        for change in ("missing", "source", "readonly", "create"):
            configuration = rendered_review()
            mounts = configuration["services"]["review"]["volumes"]
            mounted = next(m for m in mounts if m["target"] == "/app/compose.adapter-review.yaml")
            if change == "missing": mounts.remove(mounted)
            elif change == "source": mounted["source"] = str(ex.ROOT / "README.md")
            elif change == "readonly": mounted["read_only"] = False
            else: mounted["bind"]["create_host_path"] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                ar.check_compose(configuration)

    def test_startup_failures_have_fixed_categories_no_workers_or_sensitive_output(self):
        secret = "SYNTHETIC_PRIVATE_FAILURE"
        cases = (
            (cli, "verify_inputs", ValueError(secret), "private_review_provenance_failed"),
            (ex, "require_dependencies", RuntimeError(secret), "private_review_dependencies_failed"),
            (cli.getpass, "getpass", RuntimeError(secret), "private_review_credentials_unavailable"),
            (cli, "validate_review_credentials", ReviewStartupError("review_credentials_invalid"), "review_credentials_invalid"),
            (ar, "AdapterSession", RuntimeError(secret), "private_review_session_initialization_failed"),
            (ar, "review_fingerprint", FileNotFoundError(secret), "private_review_fingerprint_failed"),
            (cli, "running_review_server", ReviewStartupError("review_bind_failed"), "review_bind_failed"),
            (cli, "running_review_server", RuntimeError(secret), "private_review_server_initialization_failed"),
        )
        for owner, name, error, expected in cases:
            with self.subTest(category=expected), ExitStack() as stack:
                session = ar.AdapterSession("synthetic-private-passphrase")
                stack.callback(session.close)
                stack.enter_context(patch.object(sys, "argv", [str(SCRIPT), "--adapter", "synthetic-final",
                    "--comparison", "synthetic-comparison", "--output", "synthetic-output", "--confirm-exclusive-gpu"]))
                stack.enter_context(patch.object(sys.stdin, "isatty", return_value=True))
                stack.enter_context(patch.object(ex, "fresh_path", return_value=Path("synthetic-output")))
                stack.enter_context(patch.object(cli, "verify_inputs", return_value=(ex.Settings("a"*40, "b"*40), "c"*64)))
                stack.enter_context(patch.object(ex, "require_dependencies"))
                stack.enter_context(patch.object(cli.getpass, "getpass", return_value="synthetic-private-passphrase"))
                stack.enter_context(patch.object(ar, "AdapterSession", return_value=session))
                stack.enter_context(patch.object(ar, "review_fingerprint", return_value="d"*64))
                workers = stack.enter_context(patch.object(cli, "run_workers"))
                server = stack.enter_context(patch.object(cli, "running_review_server"))
                stack.enter_context(patch.object(owner, name, side_effect=error))
                out = stack.enter_context(redirect_stdout(io.StringIO()))
                err = stack.enter_context(redirect_stderr(io.StringIO()))
                self.assertEqual(cli.main(), 1)
                self.assertEqual(json.loads(out.getvalue()), {"status": "error", "category": expected})
                self.assertNotIn(secret, out.getvalue() + err.getvalue())
                self.assertNotIn("adapter_review_ready", out.getvalue())
                workers.assert_not_called()
                if expected == "private_review_fingerprint_failed":
                    self.assertEqual(session._password, b"")
                    server.assert_not_called()

    def test_corrected_startup_reaches_ready_before_fake_workers(self):
        with ExitStack() as stack:
            session = ar.AdapterSession("synthetic-private-passphrase")
            stack.callback(session.close)
            stack.enter_context(patch.object(sys, "argv", [str(SCRIPT), "--adapter", "synthetic-final",
                "--comparison", "synthetic-comparison", "--output", "synthetic-output", "--confirm-exclusive-gpu"]))
            stack.enter_context(patch.object(sys.stdin, "isatty", return_value=True))
            output = Mock()
            output.open.return_value.__enter__ = Mock(return_value=io.StringIO())
            output.open.return_value.__exit__ = Mock(return_value=False)
            stack.enter_context(patch.object(ex, "fresh_path", return_value=output))
            stack.enter_context(patch.object(cli, "verify_inputs", return_value=(ex.Settings("a"*40, "b"*40), "c"*64)))
            stack.enter_context(patch.object(ex, "require_dependencies"))
            stack.enter_context(patch.object(cli.getpass, "getpass", return_value="synthetic-private-passphrase"))
            stack.enter_context(patch.object(ar, "AdapterSession", return_value=session))
            server = stack.enter_context(patch.object(cli, "running_review_server"))
            out = stack.enter_context(redirect_stdout(io.StringIO()))
            def workers(*args):
                self.assertIn("adapter_review_ready", out.getvalue())
                server.return_value.__enter__.assert_called_once()
                return []
            stack.enter_context(patch.object(cli, "run_workers", side_effect=workers))
            self.assertEqual(cli.main(), 1)  # No fabricated passing arms.
            messages = [json.loads(line)["category"] for line in out.getvalue().splitlines()]
            self.assertEqual(messages, ["adapter_review_ready", "private_review_metadata_saved"])
            self.assertEqual(session._password, b"")

    def test_compose_empty_placement_passes_cli_without_mutating_input(self):
        configuration = rendered_review()
        configuration["services"]["review"]["deploy"]["placement"] = {}
        original = copy.deepcopy(configuration)
        ar.check_compose(configuration)
        self.assertEqual(configuration, original)
        output = io.StringIO()
        with patch.object(sys, "argv", [str(SCRIPT), "--check-config"]), \
                patch.object(sys, "stdin", io.StringIO(json.dumps(configuration))), redirect_stdout(output):
            self.assertEqual(cli.main(), 0)
        self.assertEqual(json.loads(output.getvalue()),
                         {"status": "ok", "category": "adapter_review_config_verified"})

    def test_compose_nonempty_or_malformed_placement_and_extra_fields_fail_closed(self):
        for placement in ({"constraints": ["node.role == manager"]}, {"constraints": []}, None, [], False, ""):
            configuration = rendered_review()
            configuration["services"]["review"]["deploy"]["placement"] = placement
            with self.subTest(placement=placement), self.assertRaises(ValueError):
                ar.check_compose(configuration)
        configuration = rendered_review()
        configuration["services"]["review"]["deploy"].update(placement={}, replicas=2)
        with self.assertRaises(ValueError):
            ar.check_compose(configuration)

    def setup_session(self, idle=600):
        session = ar.AdapterSession("synthetic-private-passphrase", idle_timeout=idle)
        client = TestClient(ar.app(session), base_url="http://127.0.0.1:8765")
        executor = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(executor.shutdown, wait=True)
        self.addCleanup(session.close)
        self.addCleanup(client.close)
        return session, client, executor

    def login(self, client):
        page = client.get("/")
        csrf = re.search(r"const csrf='([a-f0-9]+)'", page.text)[1]
        response = client.post("/login", json={"passphrase": "synthetic-private-passphrase"},
                               headers={"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": csrf})
        self.assertEqual(response.status_code, 200)
        csrf = re.search(r"const csrf='([a-f0-9]+)'", client.get("/").text)[1]
        return {"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": csrf}

    def pending(self, session, executor, fixture="t19-heldout-1", arm="baseline", text="SYNTHETIC_PRIVATE_OUTPUT"):
        channel = session.begin_worker(arm)
        future = executor.submit(session.review, ar.ReviewItem(fixture_id=fixture, arm=arm, answer=text), channel.key)
        for _ in range(300):
            current = session.current()
            if current["state"] == "review":
                return current, future, channel
            time.sleep(.01)
        self.fail("Synthetic review item not ready")

    def grade(self, category="condition"):
        return dict(factual_correctness="PASS", conditional_reasoning="PASS" if category == "condition" else "NOT_APPLICABLE",
                    unsupported_claims="PASS")

    def test_reference_is_canonical_and_never_derived_from_the_draft(self):
        session, client, executor = self.setup_session()
        current, future, _ = self.pending(session, executor)
        item = session.lookup[current["fixture_id"]]
        self.assertEqual(current["reference"], item["answer"])
        self.assertNotEqual(current["reference"], current["answer"])
        self.assertNotIn("verdict", current)
        self.assertNotIn("exact_reference_match", current)
        session.end_worker(); future.result(timeout=2)

    def test_authentication_origin_host_csrf_and_security_headers(self):
        session, client, executor = self.setup_session()
        self.assertEqual(client.get("/item").status_code, 403)
        headers = self.login(client)
        current, future, _ = self.pending(session, executor)
        payload = dict(nonce=current["nonce"], action="SUBMIT", grades=self.grade())
        for changes in ({"Host": "unexpected.invalid"}, {"Origin": "http://unexpected.invalid"}, {"X-CSRF-Token": "invalid"}):
            response = client.post("/grade", json=payload, headers={**headers, **changes})
            self.assertEqual(response.status_code, 403)
            self.assertEqual(response.headers["cache-control"], "no-store")
        page = client.get("/")
        self.assertEqual(page.headers["x-frame-options"], "DENY")
        self.assertIn("frame-ancestors 'none'", page.headers["content-security-policy"])
        self.assertIn("default-src 'none'", page.headers["content-security-policy"])
        self.assertIn("httponly", self.login_cookie(client).lower())
        session.end_worker(); future.result(timeout=2)

    def login_cookie(self, client):
        return client.get("/").headers["set-cookie"]

    def test_no_defaults_and_all_content_is_rendered_as_text(self):
        self.assertIn("p.textContent=", ar.PAGE)
        self.assertNotIn("innerHTML", ar.PAGE)
        self.assertNotIn(".checked=true", ar.PAGE)
        self.assertNotIn("localStorage", ar.PAGE)
        self.assertNotIn("sessionStorage", ar.PAGE)
        self.assertNotIn("serviceWorker", ar.PAGE)
        self.assertIn("Independent reference answer", ar.PAGE)
        session, client, executor = self.setup_session()
        current, future, _ = self.pending(session, executor, text='<script>SYNTHETIC_PRIVATE_OUTPUT</script>')
        self.assertNotIn("SYNTHETIC_PRIVATE_OUTPUT", client.get("/").text)
        session.end_worker(); future.result(timeout=2)

    def test_atomic_grade_rejects_missing_fields_and_inappropriate_na(self):
        session, client, executor = self.setup_session()
        headers = self.login(client)
        current, future, _ = self.pending(session, executor)
        for grades in ({}, {"factual_correctness": "PASS"}, {**self.grade(), "conditional_reasoning": "NOT_APPLICABLE"}):
            self.assertEqual(client.post("/grade", json=dict(nonce=current["nonce"], action="SUBMIT", grades=grades), headers=headers).status_code, 409)
        self.assertEqual(session.current()["state"], "review")
        session.end_worker(); future.result(timeout=2)

    def test_stale_duplicate_submissions_and_memory_cleanup(self):
        session, client, executor = self.setup_session()
        headers = self.login(client)
        current, future, _ = self.pending(session, executor)
        stale = ("0" if current["nonce"][0] != "0" else "1") + current["nonce"][1:]
        self.assertEqual(client.post("/grade", json=dict(nonce=stale, action="SKIP"), headers=headers).status_code, 409)
        payload = dict(nonce=current["nonce"], action="SUBMIT", grades=self.grade())
        self.assertEqual(client.post("/grade", json=payload, headers=headers).status_code, 200)
        result = future.result(timeout=2)
        self.assertEqual(result["grades"], self.grade())
        self.assertIsNone(session._pending)
        self.assertEqual(client.post("/grade", json=payload, headers=headers).status_code, 409)
        self.assertNotIn("SYNTHETIC_PRIVATE_OUTPUT", json.dumps(session.decisions))

    def test_worker_capability_scope_and_nonheldout_ids_are_rejected(self):
        session, client, executor = self.setup_session()
        channel = session.begin_worker("baseline")
        for fixture, arm, key in (("t19-train-1", "baseline", channel.key), ("t19-heldout-1", "adapter", channel.key),
                                  ("t19-heldout-99", "baseline", channel.key), ("t19-heldout-1", "baseline", "invalid")):
            response = client.post("/worker/review", json=dict(fixture_id=fixture, arm=arm, answer="synthetic"), headers={"X-Worker-Key": key})
            self.assertEqual(response.status_code, 409)

    def test_skip_and_cancel_are_never_passes(self):
        for action in ("SKIP", "CANCEL"):
            session, client, executor = self.setup_session()
            headers = self.login(client)
            current, future, _ = self.pending(session, executor)
            self.assertEqual(client.post("/grade", json=dict(nonce=current["nonce"], action=action), headers=headers).status_code, 200)
            self.assertTrue(all(v == "UNGRADED" for v in future.result(timeout=2)["grades"].values()))
            if action == "CANCEL":
                self.assertEqual(session.stopped, "review_cancelled")

    def test_graded_abstention_uses_independent_reference_not_format_metric(self):
        for category in ("missing", "condition"):
            item = next(i for i in ex.load_splits()["heldout"] if i["category"] == category)
            grades = self.grade(category)
            if category == "condition":
                grades["factual_correctness"] = "FAIL"
            row = cmp.score(item, ex.ABSTAIN, grades)
            self.assertEqual(row["grades"]["factual_correctness"], "PASS" if category == "missing" else "FAIL")
            self.assertEqual(row["abstention_correct"], category == "missing")

    def test_finite_idle_timeout_erases_item(self):
        session, client, executor = self.setup_session(idle=1)
        _, future, _ = self.pending(session, executor)
        with self.assertRaises(ReviewStopped):
            future.result(timeout=3)
        self.assertIsNone(session._pending)

    def test_static_gpu_compose_preserves_gateway_and_readonly_paths(self):
        ar.check_compose(rendered_review())
        for changed in ("publisher", "cache", "credentials", "mount", "runtime"):
            c = rendered_review()
            if changed == "publisher": c["services"]["review"]["ports"] = [{"published": "8765", "target": 8765}]
            elif changed == "cache": c["services"]["review"]["volumes"][2]["read_only"] = False
            elif changed == "credentials": c["services"]["review"]["environment"]["HF_TOKEN"] = "SYNTHETIC_PRIVATE"
            elif changed == "mount": c["services"]["review"]["volumes"][-1]["source"] = str(ex.ROOT.parent)
            else: c["services"]["review"]["runtime"] = "unexpected"
            with self.subTest(changed=changed), self.assertRaises(Exception): ar.check_compose(c)

    def test_twenty_fake_outputs_are_graded_serially_without_gpu(self):
        session, client, executor = self.setup_session()
        headers = self.login(client)
        order = []
        settings = ex.Settings("a"*40, "b"*40)
        class DirectReviewer:
            def __init__(self, channel, arm): self.channel, self.arm = channel, arm
            def grade(self, item, text):
                decision = session.review(ar.ReviewItem(fixture_id=item["id"], arm=self.arm, answer=text), self.channel.key)
                return decision["grades"]
            def close(self): pass
        def fake_worker(settings, arm, adapter):
            rows = [cmp.score(item, item["answer"]) for item in ex.load_splits()["heldout"]]
            return dict(arm=arm, records=rows, settings=asdict(settings), status="ok", source_sha256=ex.source_hash(),
                        dataset_sha256=ex.dataset_hash(), dependencies=ex.dependencies())
        def runner(command, **kwargs):
            payload = json.loads(kwargs["input"]); order.append(payload["arm"])
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(ar.worker(payload)))
        with patch.object(ar, "AdapterReviewer", DirectReviewer), patch.object(cmp, "worker", side_effect=fake_worker), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            future = executor.submit(cli.run_workers, session, SCRIPT, settings, Path("fake"), 60, runner)
            completed = set()
            deadline = time.monotonic() + 50
            while len(completed) < 20 and time.monotonic() < deadline:
                item = session.current()
                if item["state"] == "review" and item["nonce"] not in completed:
                    response = client.post("/grade", headers=headers, json=dict(nonce=item["nonce"], action="SUBMIT", grades=self.grade(item["category"])))
                    self.assertEqual(response.status_code, 200); completed.add(item["nonce"])
                time.sleep(.01)
            reports = future.result(timeout=10)
        self.assertEqual(order, ["baseline", "adapter"])
        self.assertEqual(len(completed), 20)
        self.assertTrue(all(r["acceptance"] == "PASS" for r in reports))
        self.assertEqual(len(session.decisions), 20)
        self.assertEqual(out.getvalue() + err.getvalue(), "")
        self.assertNotIn("answer", json.dumps(reports))

    def test_worker_failure_stops_further_generation_and_discards_raw_errors(self):
        session, client, executor = self.setup_session()
        calls = []
        def runner(*args, **kwargs):
            calls.append(1)
            raise subprocess.TimeoutExpired("synthetic", 1, output="SYNTHETIC_PRIVATE_OUTPUT")
        with redirect_stdout(io.StringIO()) as out:
            reports = cli.run_workers(session, SCRIPT, ex.Settings("a"*40, "b"*40), Path("fake"), 60, runner)
        self.assertEqual(len(calls), 1)
        self.assertEqual(reports[0]["status"], "error")
        self.assertNotIn("SYNTHETIC_PRIVATE", json.dumps(reports) + out.getvalue())
        self.assertIsNone(session._worker_key)

    def test_review_source_change_invalidates_all_reports(self):
        session, client, executor = self.setup_session()
        settings = ex.Settings("a"*40, "b"*40)
        def runner(command, **kwargs):
            payload = json.loads(kwargs["input"])
            rows = [cmp.score(item, item["answer"], self.grade(item["category"])) for item in ex.load_splits()["heldout"]]
            report = dict(arm=payload["arm"], records=rows, settings=asdict(settings), status="ok",
                          source_sha256=ex.source_hash(), dataset_sha256=ex.dataset_hash(), dependencies=ex.dependencies(), review_sha256="before")
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(report))
        with patch.object(ar, "review_fingerprint", side_effect=["before", "after"]):
            reports = cli.run_workers(session, SCRIPT, settings, Path("fake"), 60, runner)
        self.assertEqual(len(reports), 2)
        self.assertTrue(all(r["reason"] == "reproducibility_failure" and r["acceptance"] == "FAIL" for r in reports))

    def test_partial_cancellation_preserves_completed_labels_and_stops_adapter(self):
        session, client, executor = self.setup_session()
        calls = []
        item = ex.load_splits()["heldout"][0]
        grades = self.grade(item["category"])
        session.decisions.append(dict(arm="baseline", fixture_id=item["id"], action="SUBMIT", grades=grades))
        def runner(command, **kwargs):
            calls.append(1)
            report = dict(arm="baseline", status="cancelled", reason="review_cancelled",
                          review_sha256=ar.review_fingerprint(), records=[cmp.score(item, item["answer"], grades)])
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(report))
        reports = cli.run_workers(session, SCRIPT, ex.Settings("a"*40, "b"*40), Path("fake"), 60, runner)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(reports[0]["records"]), 1)
        self.assertEqual(len(session.decisions), 1)


if __name__ == "__main__":
    unittest.main()
