"""Run real API/graph/retrieval orchestration with fake reusable model loaders."""

import io
import os
import types
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from agentic_llm_research_assistant.agents import pdf_workflow
from agentic_llm_research_assistant.api import main as api
from agentic_llm_research_assistant.api.document_cache import DocumentCache
from agentic_llm_research_assistant.models import generation
from agentic_llm_research_assistant.models.runtime import ModelCache
from agentic_llm_research_assistant.rag import reranking, semantic_retriever
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.pdf_loader import PDFPageRecord
from agentic_llm_research_assistant.rag.question_answering import INSUFFICIENT


class Batch(dict):
    """Minimal tokenizer batch implementing device placement."""

    def to(self, device):
        return self


class APIModelReuseTests(unittest.TestCase):
    """Verify process-lifetime models, request-local indexes, and fallback reuse."""

    def exercise_two_requests(
        self, fallback: bool, *, cache_enabled: bool = False,
        same_filename: bool = False, changed_bytes: bool = False,
    ) -> None:
        stream = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(stream)
        embedding = Mock()
        embedding.encode.side_effect = lambda texts, **kwargs: np.array(
            [[1.0, 0.0] for _ in texts], dtype=np.float32
        )
        scorer = Mock()
        scorer.predict.side_effect = lambda pairs, **kwargs: [1.0] * len(pairs)
        tokenizer = Mock()
        tokenizer.return_value = Batch(input_ids=np.array([[1, 2]]))
        tokenizer.apply_chat_template.return_value = "synthetic chat"
        valid = "Source: S1\nAnswer: Supported."
        tokenizer.decode.side_effect = ([INSUFFICIENT, valid] * 2 if fallback
                                        else [valid, valid])
        qwen = Mock()
        qwen.device = "cuda:0"
        qwen.generate.return_value = np.array([[1, 2, 3]])
        torch = types.ModuleType("torch")
        torch.inference_mode = nullcontext
        with (
            patch.object(qa, "verify_answer_support", return_value=True),
            patch.object(qa, "select_source", return_value="S1"),
            patch.dict(os.environ, {"PDF_QA_DOCUMENT_CACHE": "1" if cache_enabled else "0"}),
            patch.object(api, "_document_cache", DocumentCache()),
            patch.object(api, "_model_cache", ModelCache()),
            patch.object(pdf_workflow, "load_pdf_pages", return_value=[
                PDFPageRecord("upload.pdf", 17, "alpha evidence")
            ]) as load_pdf,
            patch("agentic_llm_research_assistant.rag.prepared_document.load_pdf_pages",
                  side_effect=load_pdf),
            patch.object(semantic_retriever, "_create_model",
                         return_value=embedding) as load_minilm,
            patch.object(reranking, "_load_cross_encoder", return_value=scorer) as load_cross,
            patch.object(generation, "_load_qwen", return_value=(tokenizer, qwen)) as load_qwen,
            patch.object(semantic_retriever.faiss, "IndexFlatIP",
                         wraps=semantic_retriever.faiss.IndexFlatIP) as build_index,
            patch.dict("sys.modules", {"torch": torch}),
            TestClient(api.app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
            for loader in [load_minilm, load_cross, load_qwen]:
                loader.assert_not_called()
            filenames = ["first.pdf", "first.pdf" if same_filename else "second.pdf"]
            for number, filename in enumerate(filenames):
                content = stream.getvalue() + (b"\n% changed bytes\n" if changed_bytes and number else b"")
                response = client.post("/ask", data={"question": "alpha?"}, files={
                    "pdf": (filename, content, "application/pdf")
                })
                self.assertEqual(response.status_code, 200, response.text)
                payload = response.json()
                self.assertEqual(payload["status"], "answered")
                self.assertEqual(payload["fallback_used"], fallback)
                self.assertEqual(payload["citations"][0], {
                    "source_id": "S1", "filename": filename,
                    "page_number": 17, "chunk_number": 1,
                })
            load_minilm.assert_called_once_with(True)
            load_cross.assert_called_once_with()
            load_qwen.assert_called_once_with(True)
            preparations = 1 if cache_enabled and same_filename and not changed_bytes else 2
            self.assertEqual(load_pdf.call_count, preparations)
            expected_indexes = preparations if cache_enabled else (4 if fallback else 2)
            self.assertEqual(build_index.call_count, expected_indexes)
            self.assertEqual(qwen.generate.call_count, 4 if fallback else 2)
            expected_encodes = (preparations + 2 * (2 if fallback else 1)
                                if cache_enabled else (8 if fallback else 4))
            self.assertEqual(embedding.encode.call_count, expected_encodes)
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(load_minilm.call_count, 1)
            self.assertEqual(load_cross.call_count, 1)
            self.assertEqual(load_qwen.call_count, 1)

    def test_two_requests_reuse_all_three_models(self) -> None:
        self.exercise_two_requests(fallback=False)

    def test_fallback_reuses_minilm_and_qwen_within_and_between_requests(self) -> None:
        self.exercise_two_requests(fallback=True)

    def test_failed_load_is_not_cached(self) -> None:
        cache = ModelCache()
        loader = Mock(side_effect=[RuntimeError("synthetic failure"), object()])
        with self.assertRaises(RuntimeError):
            cache.get("synthetic", loader)
        model = cache.get("synthetic", loader)
        self.assertIs(cache.get("synthetic", loader), model)
        self.assertEqual(loader.call_count, 2)

    def test_document_cache_reuses_chunks_indexes_and_fallback_indexes(self) -> None:
        self.exercise_two_requests(fallback=True, cache_enabled=True, same_filename=True)

    def test_document_cache_changed_bytes_under_same_filename_miss(self) -> None:
        self.exercise_two_requests(fallback=False, cache_enabled=True,
                                   same_filename=True, changed_bytes=True)

    def test_document_cache_identical_bytes_different_filename_miss(self) -> None:
        self.exercise_two_requests(fallback=False, cache_enabled=True)

    def test_disabled_document_cache_reparses_identical_uploads(self) -> None:
        self.exercise_two_requests(fallback=False, same_filename=True)

    def test_document_cache_events_only_when_timing_enabled(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TIMING": "1"}):
            with self.assertLogs("uvicorn.error", level="INFO") as logs:
                self.exercise_two_requests(fallback=False, cache_enabled=True, same_filename=True)
        messages = [record.getMessage() for record in logs.records]
        self.assertEqual(sum("stage=document_cache_miss " in line for line in messages), 1)
        self.assertEqual(sum("stage=document_cache_hit " in line for line in messages), 1)
        self.assertNotIn("first.pdf", "\n".join(messages))
        with (
            patch.dict(os.environ, {"PDF_QA_TIMING": "0"}),
            patch("agentic_llm_research_assistant.models.timing._logger.info") as log,
        ):
            self.exercise_two_requests(fallback=False, cache_enabled=True, same_filename=True)
        log.assert_not_called()

    def test_opt_in_timing_stages_attempts_and_cold_loads_only(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TIMING": "1"}):
            with self.assertLogs("uvicorn.error", level="INFO") as logs:
                self.exercise_two_requests(fallback=True)
        messages = [record.getMessage() for record in logs.records]
        for message in messages:
            self.assertRegex(message, r"^pdf_qa_timing stage=[a-z_]+ attempt=[012] "
                             r"duration_seconds=\d+\.\d{6} count=\d+$")
        for stage in ["model_load_minilm", "model_load_cross_encoder", "model_load_qwen"]:
            self.assertEqual(sum(f"stage={stage} " in line for line in messages), 1)
        for stage in ["upload_handling", "pdf_parse_chunk", "total_ask"]:
            self.assertEqual(sum(f"stage={stage} " in line for line in messages), 2)
        for stage in ["document_embedding", "query_embedding", "retrieval_fusion", "qwen_generation"]:
            for number in [1, 2]:
                self.assertTrue(any(f"stage={stage} attempt={number} " in line for line in messages))
        self.assertEqual(sum("stage=cross_encoder_reranking " in line for line in messages), 2)
        for forbidden in ["alpha?", "alpha evidence", "Supported", "first.pdf", "second.pdf",
                          "upload.pdf", "hf_cache", "credentials", "question"]:
            self.assertNotIn(forbidden, "\n".join(messages))

    def test_timing_disabled_by_default(self) -> None:
        with (
            patch.dict(os.environ, {"PDF_QA_TIMING": "0"}),
            patch("agentic_llm_research_assistant.models.timing._logger.info") as log,
        ):
            self.exercise_two_requests(fallback=False)
        log.assert_not_called()


if __name__ == "__main__":
    unittest.main()
