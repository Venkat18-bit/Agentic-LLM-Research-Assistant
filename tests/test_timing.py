"""Numerical timing events remain safe and complete on error paths."""

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from agentic_llm_research_assistant.api.main import app
from agentic_llm_research_assistant.models.timing import attempt, request_timing, span


class TimingTests(unittest.TestCase):
    """Never log exception values or request values, including on failures."""

    def test_exception_logs_duration_not_exception_content(self) -> None:
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            with self.assertRaisesRegex(RuntimeError, "sensitive sentinel"):
                with request_timing(), attempt(2), span("qwen_generation"):
                    raise RuntimeError("sensitive sentinel")
        messages = "\n".join(record.getMessage() for record in logs.records)
        self.assertIn("stage=qwen_generation attempt=2", messages)
        self.assertIn("stage=total_ask attempt=0", messages)
        self.assertNotIn("sensitive sentinel", messages)

    def test_health_does_not_emit_timing_or_load_models(self) -> None:
        with (
            patch.dict(os.environ, {"PDF_QA_TIMING": "1"}),
            patch("agentic_llm_research_assistant.api.main.run_pdf_workflow") as run,
            patch("agentic_llm_research_assistant.models.timing._logger.info") as log,
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
        run.assert_not_called()
        log.assert_not_called()


if __name__ == "__main__":
    unittest.main()
