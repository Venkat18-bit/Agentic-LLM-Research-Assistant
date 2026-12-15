"""Connected local app checks: real HTTP/PDF/indexes/graph/UI, fake ML only."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest
import uvicorn

from agentic_llm_research_assistant.api import main as api
from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.models.runtime import ModelCache
from agentic_llm_research_assistant.rag import question_answering as qa, semantic_retriever, reranking

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "src/agentic_llm_research_assistant/frontend/app.py"


def synthetic_pdf():
    writer = PdfWriter()
    for text in ("The annex has reading desks.", "", "The campus library opens at 09:00 on weekdays."):
        page = writer.add_blank_page(width=400, height=300)
        if text:
            page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})})})
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 20 260 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = stream
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


@contextmanager
def local_api():
    """An ephemeral loopback server; no reloaders, GPU loads, or access logs."""
    sock = socket.socket()
    server = thread = None
    try:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        quiet = {"version": 1, "disable_existing_loggers": False,
                 "handlers": {"quiet": {"class": "logging.NullHandler"}},
                 "loggers": {name: {"handlers": ["quiet"], "propagate": False}
                             for name in ("uvicorn", "uvicorn.error", "uvicorn.access")}}
        server = uvicorn.Server(uvicorn.Config(api.app, access_log=False, log_config=quiet, log_level="critical"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Local test server unavailable")
            time.sleep(.01)
        yield origin
    finally:
        if server:
            server.should_exit = True
        if thread:
            thread.join(timeout=5)
        sock.close()
        if thread and thread.is_alive():
            raise RuntimeError("Local test server cleanup failed")


class ApplicationIntegrationTests(unittest.TestCase):
    def test_streamlit_real_http_pdf_indexes_graph_and_citations_with_fake_ml(self):
        stages = []
        class Encoder:
            def encode(self, texts, **kwargs):
                stages.append("embedding")
                return np.array([[1., 0.] if "library" in text else [0., 1.] for text in texts], dtype=np.float32)
        class Scorer:
            def predict(self, pairs, **kwargs):
                stages.append("reranking")
                return [1. if "opens" in text else 0. for _, text in pairs]
        def generate(messages, **kwargs):
            choices = kwargs.get("allowed_responses")
            if choices and "SUPPORTED" in choices:
                stages.append("support")
                output = "SUPPORTED"
            elif choices:
                stages.append("selection")
                payload = json.loads(messages[-1]["content"])
                output = "NONE" if "salary" in payload["question"] else next(
                    p["id"] for p in payload["passages"] if "opens" in p["text"])
            else:
                stages.append("drafting")
                payload = json.loads(messages[-1]["content"].split("\n\nRESPONSE FORMAT", 1)[0])
                output = f'Source: {payload["evidence_passages"][0]["id"]}\nAnswer: The library opens at 09:00 on weekdays.'
            return GenerationResult(output, "synthetic-test", "cpu")
        with patch.dict(os.environ, {"PDF_QA_DOCUMENT_CACHE": "0", "PDF_QA_TIMING": "0", "PDF_QA_TRACE": "0"}), \
                patch.object(api, "_model_cache", ModelCache()), \
                patch.object(semantic_retriever, "_create_model", return_value=Encoder()), \
                patch.object(reranking, "_load_cross_encoder", return_value=Scorer()), \
                patch.object(qa, "generate_chat", side_effect=generate), local_api() as origin, \
                patch.dict(os.environ, {"PDF_QA_API_URL": origin}):
            with httpx.Client(trust_env=False) as client:
                self.assertEqual(client.get(origin + "/health").json(), {"status": "ok"})
            app = AppTest.from_file(str(FRONTEND), default_timeout=20).run()
            app.session_state["pdf"] = ("synthetic-release.pdf", synthetic_pdf())
            app.text_area[0].input("When does the campus library open on weekdays?")
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            self.assertEqual(app.session_state["result"].status, "answered")
            source = app.dataframe[0].value.iloc[0]
            self.assertEqual((source["Filename"], source["PDF page"], source["Chunk"]), ("synthetic-release.pdf", 3, 1))
            self.assertTrue(any("[S1]" in text.value for text in app.text))
            for stage in ("embedding", "reranking", "selection", "drafting", "support"):
                self.assertIn(stage, stages)
            before = stages.count("selection")
            app.text_area[0].input("What is the campus librarian's salary?")
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state["result"].status, "insufficient_evidence")
            self.assertEqual(app.session_state["result"].citations, [])
            self.assertTrue(app.session_state["result"].fallback_used)
            self.assertEqual(stages.count("selection") - before, 2)

    def test_private_artifacts_are_ignored_but_example_configuration_is_shareable(self):
        if not shutil.which("git") or not (ROOT / ".git").exists():
            self.skipTest("Git checkout required for release ignore-rule verification")
        paths = ["quality_pilot_results.json", "quality_pilot_results_utf8.json", ".env", ".venv/private",
                 "hf_cache/private", "data/example.pdf", "adapters/private/adapter_model.safetensors",
                 "outputs/private/review.json", "indexes/local.faiss", "logs/local.log"]
        checked = subprocess.run(["git", "check-ignore", "-z", "--stdin"], input=("\0".join(paths)+"\0").encode(),
                                 capture_output=True, cwd=ROOT)
        self.assertEqual(checked.returncode, 0)
        self.assertEqual(set(checked.stdout.decode().rstrip("\0").split("\0")), set(paths))
        checked = subprocess.run(["git", "check-ignore", ".env.example"], capture_output=True, cwd=ROOT)
        self.assertEqual(checked.returncode, 1)
        self.assertIn("HF_TOKEN=\n", (ROOT / ".env.example").read_text())


if __name__ == "__main__":
    unittest.main()
