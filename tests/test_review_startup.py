"""Startup categories and cleanup: fake failures plus one real CPU-only server."""

import importlib.util
import io
import json
import socket
import threading
import types
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from agentic_llm_research_assistant.evaluation import answer_quality as quality
from agentic_llm_research_assistant.evaluation import review_server
from agentic_llm_research_assistant.evaluation.human_review import (
    ReviewSession, ReviewStartupError, validate_review_credentials,
)


class ReviewStartupTests(unittest.TestCase):
    def session(self):
        return ReviewSession("synthetic-startup-passphrase", 8765)

    def cli(self):
        path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_answer_quality.py"
        spec = importlib.util.spec_from_file_location("startup_quality_cli", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = [str(path), "--review-local", "--revision", "a" * 40, "--code-version", "b" * 40,
                "--image-id", "sha256:" + "c" * 64, "--confirm-exclusive-gpu"]
        return module, args

    def test_short_and_mismatched_credentials_are_classified_without_values(self):
        for first, second in (("short", "short"), ("SYNTHETIC_PRIVATE_PASSWORD", "different-password")):
            with self.assertRaises(ReviewStartupError) as caught:
                validate_review_credentials(first, second)
            self.assertEqual(caught.exception.code, "review_credentials_invalid")
            self.assertNotIn(first, str(caught.exception))

    def test_cli_invalid_credentials_never_create_session_or_workers(self):
        for values in (("short", "short"), ("synthetic-long-passphrase", "different-passphrase")):
            module, args = self.cli()
            with patch("sys.argv", args), patch("sys.stdin.isatty", return_value=True), \
                    patch("getpass.getpass", side_effect=values), \
                    patch("agentic_llm_research_assistant.evaluation.human_review.ReviewSession") as session, \
                    patch.object(quality, "run_quality_workers") as workers, \
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                self.assertEqual(module.main(), 2)
            self.assertEqual(json.loads(out.getvalue())["error_code"], "review_credentials_invalid")
            session.assert_not_called()
            workers.assert_not_called()
            self.assertNotIn(values[0], out.getvalue() + err.getvalue())

    def test_crypto_initialization_error_has_only_fixed_category(self):
        with patch("hashlib.scrypt", side_effect=RuntimeError("SYNTHETIC_PRIVATE_ERROR")):
            with self.assertRaises(ReviewStartupError) as caught:
                self.session()
        self.assertEqual(str(caught.exception), "review_session_initialization_failed")

    def test_cli_session_failure_is_classified_and_no_workers_launch(self):
        module, args = self.cli()
        with patch("sys.argv", args), patch("sys.stdin.isatty", return_value=True), \
                patch("getpass.getpass", return_value="synthetic-long-passphrase"), \
                patch("agentic_llm_research_assistant.evaluation.human_review.ReviewSession",
                      side_effect=RuntimeError("SYNTHETIC_PRIVATE_ERROR")), \
                patch.object(quality, "run_quality_workers") as workers, \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(module.main(), 2)
        self.assertEqual(json.loads(out.getvalue())["error_code"], "review_session_initialization_failed")
        self.assertNotIn("SYNTHETIC_PRIVATE", out.getvalue() + err.getvalue())
        workers.assert_not_called()

    def test_container_guard_failure_closes_session_without_binding(self):
        session = self.session()
        with patch.object(Path, "is_file", return_value=False), \
                patch.object(review_server.socket, "socket") as sockets, \
                patch.object(session, "close", wraps=session.close) as close:
            with self.assertRaises(ReviewStartupError) as caught:
                with review_server.running_review_server(session, container_bind=True):
                    self.fail("Should not reach ready body")
        self.assertEqual(caught.exception.code, "review_container_validation_failed")
        close.assert_called_once()
        sockets.assert_not_called()
        self.assertEqual(session._password, b"")

    def test_socket_creation_or_binding_failure_closes_resources(self):
        for creation_fails in (True, False):
            session, sock = self.session(), Mock()
            if not creation_fails:
                sock.bind.side_effect = OSError("SYNTHETIC_PRIVATE_ERROR")
            with patch.object(review_server.socket, "socket", return_value=sock,
                              side_effect=OSError("SYNTHETIC_PRIVATE_ERROR") if creation_fails else None), \
                    patch.object(session, "close", wraps=session.close) as close:
                with self.assertRaises(ReviewStartupError) as caught:
                    with review_server.running_review_server(session):
                        self.fail("Should not start")
            self.assertEqual(caught.exception.code, "review_bind_failed")
            close.assert_called_once()
            if not creation_fails:
                sock.close.assert_called_once()

    def test_configuration_failure_closes_session_and_socket(self):
        session, sock = self.session(), Mock()
        with patch.object(review_server.socket, "socket", return_value=sock), \
                patch("uvicorn.Config", side_effect=RuntimeError("SYNTHETIC_PRIVATE_ERROR")), \
                patch.object(session, "close", wraps=session.close) as close:
            with self.assertRaises(ReviewStartupError) as caught:
                with review_server.running_review_server(session):
                    self.fail("Should not start")
        self.assertEqual(caught.exception.code, "review_server_start_failed")
        close.assert_called_once()
        sock.close.assert_called_once()

    def test_server_construction_failure_closes_resources(self):
        session, sock = self.session(), Mock()
        with patch.object(review_server.socket, "socket", return_value=sock), patch("uvicorn.Config"), \
                patch("uvicorn.Server", side_effect=RuntimeError("SYNTHETIC_PRIVATE_ERROR")):
            with self.assertRaises(ReviewStartupError) as caught:
                with review_server.running_review_server(session):
                    self.fail("Should not start")
        self.assertEqual(caught.exception.code, "review_server_start_failed")
        self.assertEqual(session._password, b"")
        sock.close.assert_called_once()

    def test_thread_start_failure_does_not_join_unstarted_thread(self):
        session, sock = self.session(), Mock()
        server = types.SimpleNamespace(started=False, should_exit=False, run=Mock())
        thread = Mock()
        thread.start.side_effect = RuntimeError("SYNTHETIC_PRIVATE_ERROR")
        with patch.object(review_server.socket, "socket", return_value=sock), patch("uvicorn.Config"), \
                patch("uvicorn.Server", return_value=server), \
                patch.object(review_server.threading, "Thread", return_value=thread):
            with self.assertRaises(ReviewStartupError) as caught:
                with review_server.running_review_server(session):
                    self.fail("Should not start")
        self.assertEqual(caught.exception.code, "review_server_start_failed")
        self.assertTrue(server.should_exit)
        thread.join.assert_not_called()
        sock.close.assert_called_once()
        self.assertEqual(session._password, b"")

    def test_thread_construction_failure_closes_session_and_socket(self):
        session, sock = self.session(), Mock()
        server = types.SimpleNamespace(started=False, should_exit=False, run=Mock())
        with patch.object(review_server.socket, "socket", return_value=sock), patch("uvicorn.Config"), \
                patch("uvicorn.Server", return_value=server), \
                patch.object(review_server.threading, "Thread", side_effect=RuntimeError("SYNTHETIC_PRIVATE_ERROR")):
            with self.assertRaises(ReviewStartupError) as caught:
                with review_server.running_review_server(session):
                    self.fail("Should not start")
        self.assertEqual(caught.exception.code, "review_server_start_failed")
        self.assertTrue(server.should_exit)
        sock.close.assert_called_once()
        self.assertEqual(session._password, b"")

    def test_real_thread_failure_transfers_no_exception_or_traceback(self):
        session, sock = self.session(), Mock()
        server = types.SimpleNamespace(started=False, should_exit=False,
                                       run=Mock(side_effect=SystemExit("SYNTHETIC_PRIVATE_ERROR")))
        real_thread = threading.Thread
        threads = []
        def factory(**kwargs):
            thread = real_thread(**kwargs)
            threads.append(thread)
            return thread
        with patch.object(review_server.socket, "socket", return_value=sock), patch("uvicorn.Config"), \
                patch("uvicorn.Server", return_value=server), \
                patch.object(review_server.threading, "Thread", side_effect=factory), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(ReviewStartupError) as caught:
                with review_server.running_review_server(session):
                    self.fail("Should not start")
        self.assertEqual(caught.exception.code, "review_server_start_failed")
        self.assertEqual(out.getvalue() + err.getvalue(), "")
        self.assertFalse(threads[0].is_alive())
        sock.close.assert_called_once()

    def test_readiness_timeout_uses_unchanged_five_second_deadline(self):
        session, sock = self.session(), Mock()
        server = types.SimpleNamespace(started=False, should_exit=False, run=Mock())
        thread = Mock()
        thread.is_alive.side_effect = [True, False]
        with patch.object(review_server.socket, "socket", return_value=sock), patch("uvicorn.Config"), \
                patch("uvicorn.Server", return_value=server), \
                patch.object(review_server.threading, "Thread", return_value=thread), \
                patch.object(review_server, "monotonic", side_effect=[0, 5]):
            with self.assertRaises(ReviewStartupError) as caught:
                with review_server.running_review_server(session):
                    self.fail("Should not reach ready body")
        self.assertEqual(caught.exception.code, "review_readiness_timeout")
        self.assertTrue(server.should_exit)
        thread.join.assert_called_once_with(timeout=5)
        sock.close.assert_called_once()
        self.assertEqual(session._password, b"")

    def test_readiness_failure_stops_a_real_server_thread(self):
        session, sock = self.session(), Mock()
        stop = threading.Event()
        class WaitingServer:
            started = False
            @property
            def should_exit(self):
                return stop.is_set()
            @should_exit.setter
            def should_exit(self, value):
                if value:
                    stop.set()
            def run(self, **kwargs):
                stop.wait(3)
        threads = []
        real_thread = threading.Thread
        def factory(**kwargs):
            thread = real_thread(**kwargs)
            threads.append(thread)
            return thread
        with patch.object(review_server.socket, "socket", return_value=sock), patch("uvicorn.Config"), \
                patch("uvicorn.Server", return_value=WaitingServer()), \
                patch.object(review_server.threading, "Thread", side_effect=factory), \
                patch.object(review_server, "monotonic", side_effect=[0, 5]):
            with self.assertRaises(ReviewStartupError) as caught:
                with review_server.running_review_server(session):
                    self.fail("Should time out")
        self.assertEqual(caught.exception.code, "review_readiness_timeout")
        self.assertTrue(stop.is_set())
        self.assertFalse(threads[0].is_alive())
        sock.close.assert_called_once()
        self.assertEqual(session._password, b"")

    def test_cli_preserves_each_server_category_without_launching_workers(self):
        for category in ("review_container_validation_failed", "review_bind_failed",
                         "review_server_start_failed", "review_readiness_timeout"):
            module, args = self.cli()
            @contextmanager
            def failed_start(*args, **kwargs):
                raise ReviewStartupError(category)
                yield
            with patch("sys.argv", args), patch("sys.stdin.isatty", return_value=True), \
                    patch("getpass.getpass", return_value="synthetic-long-passphrase"), \
                    patch.object(review_server, "running_review_server", side_effect=failed_start), \
                    patch.object(quality, "run_quality_workers") as workers, \
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                self.assertEqual(module.main(), 2)
            self.assertEqual(json.loads(out.getvalue())["error_code"], category)
            self.assertEqual(err.getvalue(), "")
            self.assertNotIn("synthetic-long-passphrase", out.getvalue())
            workers.assert_not_called()

    def test_cli_starts_workers_only_after_ready_context(self):
        module, args = self.cli()
        ready = False
        @contextmanager
        def started(*args, **kwargs):
            nonlocal ready
            ready = True
            yield
            ready = False
        def workers(*args, **kwargs):
            self.assertTrue(ready)
            return []
        with patch("sys.argv", args), patch("sys.stdin.isatty", return_value=True), \
                patch("getpass.getpass", return_value="synthetic-long-passphrase"), \
                patch.object(review_server, "running_review_server", side_effect=started), \
                patch.object(quality, "run_quality_workers", side_effect=workers) as run, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            module.main()
        run.assert_called_once()

    def test_real_model_free_uvicorn_startup_request_and_shutdown(self):
        with socket.socket() as candidate:
            candidate.bind(("127.0.0.1", 0))
            port = candidate.getsockname()[1]
        session = ReviewSession("synthetic-startup-passphrase", port)
        with patch.object(quality.generation, "load_qwen") as load:
            with review_server.running_review_server(session):
                with httpx.Client(trust_env=False) as client:
                    response = client.get(f"http://127.0.0.1:{port}/", timeout=3)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.headers["cache-control"], "no-store")
                    self.assertEqual(client.get(f"http://127.0.0.1:{port}/item").status_code, 403)
            load.assert_not_called()
        self.assertEqual(session._password, b"")
        with socket.socket() as probe:
            self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0)


if __name__ == "__main__":
    unittest.main()
