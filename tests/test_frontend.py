"""Offline HTTP contract, session retention, and Streamlit rendering tests."""

import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from streamlit.testing.v1 import AppTest

from agentic_llm_research_assistant.frontend.client import (
    DEFAULT_API_URL, MAX_PDF_BYTES, Answer, FrontendError, ask_pdf,
    remember_upload, validate_api_url,
)

PDF = b"%PDF-1.4\nsynthetic test upload"


def answer_payload():
    return {
        "status": "answered", "answer": "Supported statement. [S1]",
        "citations": [{"source_id": "S1", "filename": "paper.pdf",
                       "page_number": 17, "chunk_number": 2}],
        "fallback_used": True,
    }


class FrontendTests(unittest.TestCase):
    """Never use a live API, model, browser, or external network in these tests."""

    def mock_client(self, response=None, error=None):
        client = Mock()
        client.post.return_value = response
        client.post.side_effect = error
        factory = patch("agentic_llm_research_assistant.frontend.client.httpx.Client")
        mocked = factory.start()
        self.addCleanup(factory.stop)
        mocked.return_value.__enter__.return_value = client
        return mocked, client

    def test_multipart_answer_and_citation_metadata(self) -> None:
        factory, client = self.mock_client(httpx.Response(200, json=answer_payload()))
        result = ask_pdf(("paper.pdf", PDF), "  What is defined?  ")
        client.post.assert_called_once_with(
            DEFAULT_API_URL + "/ask", data={"question": "What is defined?"},
            files={"pdf": ("paper.pdf", PDF, "application/pdf")},
        )
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.citations[0].page_number, 17)
        self.assertEqual(result.citations[0].chunk_number, 2)
        self.assertFalse(factory.call_args.kwargs["trust_env"])
        self.assertFalse(factory.call_args.kwargs["follow_redirects"])

    def test_abstention(self) -> None:
        self.mock_client(httpx.Response(200, json={
            "status": "insufficient_evidence", "answer": "No supported answer.",
            "citations": [], "fallback_used": True,
        }))
        self.assertEqual(ask_pdf(("paper.pdf", PDF), "Question?").status,
                         "insufficient_evidence")

    def test_missing_blank_and_oversized_inputs_skip_http(self) -> None:
        _, client = self.mock_client()
        for upload, question in [(None, "question"), (("a.pdf", PDF), " \n"),
                                 (("a.pdf", b"x" * (MAX_PDF_BYTES + 1)), "q"),
                                 (("a.pdf", b""), "q"), (("a.pdf", b"invalid"), "q")]:
            with self.subTest(question=bool(question.strip())):
                with self.assertRaises(FrontendError):
                    ask_pdf(upload, question)
        client.post.assert_not_called()

    def test_service_errors_do_not_echo_response_or_exception(self) -> None:
        for status, message in [(409, "busy"), (413, "10 MiB"),
                                (422, "could not read"), (500, "service failed"),
                                (302, "Invalid API response")]:
            with self.subTest(status=status):
                self.mock_client(httpx.Response(status, text="private response sentinel"))
                with self.assertRaisesRegex(FrontendError, message) as caught:
                    ask_pdf(("a.pdf", PDF), "q")
                self.assertNotIn("sentinel", str(caught.exception))

    def test_unavailable_and_timeout(self) -> None:
        for error, message in [(httpx.ConnectError("private sentinel"), "unavailable"),
                               (httpx.ReadTimeout("private sentinel"), "timed out")]:
            with self.subTest(error=type(error).__name__):
                self.mock_client(error=error)
                with self.assertRaisesRegex(FrontendError, message) as caught:
                    ask_pdf(("a.pdf", PDF), "q")
                self.assertNotIn("sentinel", str(caught.exception))

    def test_invalid_response_schema(self) -> None:
        invalid = [None, {}, {**answer_payload(), "fallback_used": "false"},
                   {**answer_payload(), "citations": []},
                   {**answer_payload(), "answer": " "},
                   {**answer_payload(), "citations": [{"source_id": "S1",
                    "filename": "paper.pdf", "page_number": 0, "chunk_number": 1}]}]
        for payload in invalid:
            with self.subTest(payload_type=type(payload).__name__):
                self.mock_client(httpx.Response(200, json=payload))
                with self.assertRaisesRegex(FrontendError, "Invalid API response"):
                    ask_pdf(("a.pdf", PDF), "q")
        self.mock_client(httpx.Response(200, content=b"not json"))
        with self.assertRaisesRegex(FrontendError, "Invalid API response"):
            ask_pdf(("a.pdf", PDF), "q")

    def test_loopback_only_configuration(self) -> None:
        for url in [DEFAULT_API_URL, "http://localhost:8001", "http://[::1]:8000/"]:
            self.assertEqual(validate_api_url(url), url.rstrip("/"))
        for url in ["https://public.example", "http://0.0.0.0:8000",
                    "http://localhost.example", "http://localhost:bad",
                    "http://user:secret@localhost:8000", "http://localhost/ask",
                    "http://localhost?secret=value", "http://localhost/#fragment"]:
            with self.subTest(url_type="invalid origin"):
                with self.assertRaises(FrontendError):
                    validate_api_url(url)

    def test_session_keeps_upload_for_multiple_questions_and_clears_stale_result(self) -> None:
        state = {}
        remember_upload(state, "nested/paper.pdf", PDF)
        self.mock_client(httpx.Response(200, json=answer_payload()))
        ask_pdf(state["pdf"], "First question?")
        ask_pdf(state["pdf"], "Second question?")
        self.assertEqual(state["pdf"], ("paper.pdf", PDF))
        state["result"] = "stale result"
        remember_upload(state, None, None)
        self.assertIsNone(state["pdf"])
        self.assertIsNone(state["result"])
        with self.assertRaises(FrontendError):
            remember_upload(state, "bad.pdf", b"bad")
        self.assertIsNone(state["pdf"])

    def test_streamlit_empty_submit_and_rendered_citations_offline(self) -> None:
        script = Path(__file__).resolve().parents[1] / "src" / "agentic_llm_research_assistant" / "frontend" / "app.py"
        with patch.dict(os.environ, {"PDF_QA_API_URL": DEFAULT_API_URL}):
            app = AppTest.from_file(str(script), default_timeout=15).run()
            self.assertEqual(len(app.exception), 0)
            app.button[0].click().run()
            self.assertTrue(any("Upload a PDF" in error.value for error in app.error))
            app.session_state["result"] = Answer.model_validate(answer_payload())
            app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.text[0].value, "Supported statement. [S1]")
        self.assertTrue(any(caption.value == "Semantic fallback used" for caption in app.caption))
        self.assertEqual(app.dataframe[0].value.iloc[0]["PDF page"], 17)
        self.assertEqual(app.dataframe[0].value.iloc[0]["Chunk"], 2)


if __name__ == "__main__":
    unittest.main()
