"""Offline multipart API tests; real HTTP routing, mocked local workflow."""

import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from agentic_llm_research_assistant.agents.pdf_workflow import WorkflowResult
from agentic_llm_research_assistant.api import main as api
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.pdf_loader import PDFLoadError
from agentic_llm_research_assistant.rag.question_answering import PDFAnswer


class APITests(unittest.TestCase):
    """Validate responses, input limits, cleanup, and serialized inference."""

    def setUp(self) -> None:
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)
        stream = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(stream)
        self.pdf = stream.getvalue()
        chunk = TextChunk("upload.pdf", 17, 2, "Synthetic evidence")
        self.answered = WorkflowResult(
            PDFAnswer("Supported. [S1]", {"S1": chunk}), ["hybrid_reranked"], []
        )

    def post(self, content: bytes | None = None, question: str = "Question?"):
        return self.client.post("/ask", data={"question": question}, files={
            "pdf": ("../nested/paper.pdf", self.pdf if content is None else content,
                    "application/pdf")
        })

    def test_health_skips_workflow(self) -> None:
        with patch.object(api, "run_pdf_workflow") as run:
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        run.assert_not_called()

    def test_answered_upload_uses_generated_path_and_original_basename(self) -> None:
        paths = []
        def run(path, question):
            self.assertTrue(path.is_file())
            self.assertEqual(path.name, "upload.pdf")
            self.assertEqual(path.read_bytes(), self.pdf)
            self.assertEqual(question, "Question?")
            paths.append(path)
            return self.answered
        with patch.object(api, "run_pdf_workflow", side_effect=run):
            response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "answered", "answer": "Supported. [S1]",
            "citations": [{"source_id": "S1", "filename": "paper.pdf",
                           "page_number": 17, "chunk_number": 2}],
            "fallback_used": False,
        })
        self.assertTrue(paths)
        self.assertTrue(all(not path.parent.exists() for path in paths))

    def test_abstention(self) -> None:
        result = WorkflowResult(PDFAnswer("No supported answer.", {}),
                                ["hybrid_reranked", "semantic"], [])
        with patch.object(api, "run_pdf_workflow", return_value=result):
            response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "insufficient_evidence")
        self.assertEqual(response.json()["citations"], [])
        self.assertTrue(response.json()["fallback_used"])

    def test_empty_oversized_nonpdf_and_blank_question_skip_workflow(self) -> None:
        for content, question, status in [
            (b"", "Question?", 422), (b"not a PDF", "Question?", 422),
            (b"%PDF-" + b"x" * api.MAX_PDF_BYTES, "Question?", 413),
            (self.pdf, " \t\n", 422),
        ]:
            with self.subTest(status=status, size=len(content)):
                with patch.object(api, "run_pdf_workflow") as run:
                    response = self.post(content, question)
                self.assertEqual(response.status_code, status)
                run.assert_not_called()

    def test_required_form_fields(self) -> None:
        self.assertEqual(self.client.post("/ask", data={"question": "Question?"}).status_code, 422)
        self.assertEqual(self.client.post("/ask", files={
            "pdf": ("paper.pdf", self.pdf, "application/pdf")
        }).status_code, 422)

    def test_parser_and_runtime_failures_cleanup_and_unlock(self) -> None:
        for error, status in [(PDFLoadError("synthetic parser failure"), 422),
                              (RuntimeError("synthetic runtime failure"), 500)]:
            paths = []
            def fail(path, question):
                paths.append(path)
                raise error
            with patch.object(api, "run_pdf_workflow", side_effect=fail):
                response = self.post()
            self.assertEqual(response.status_code, status)
            self.assertNotIn("synthetic", response.text)
            self.assertTrue(all(not path.parent.exists() for path in paths))
            self.assertTrue(api._inference_lock.acquire(blocking=False))
            api._inference_lock.release()

    def test_concurrent_inference_rejected_health_remains_responsive(self) -> None:
        entered, release = threading.Event(), threading.Event()
        def slow(path, question):
            entered.set()
            if not release.wait(timeout=10):
                raise RuntimeError("Synthetic test timed out")
            return self.answered
        with patch.object(api, "run_pdf_workflow", side_effect=slow) as run:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(self.post)
                try:
                    self.assertTrue(entered.wait(timeout=10))
                    self.assertEqual(self.client.get("/health").status_code, 200)
                    self.assertEqual(self.post().status_code, 409)
                finally:
                    release.set()
                self.assertEqual(future.result(timeout=10).status_code, 200)
        run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
