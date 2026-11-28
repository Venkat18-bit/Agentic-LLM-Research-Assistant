"""Offline container contracts; no daemon, downloads, models, or GPU required."""

import fnmatch
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from agentic_llm_research_assistant.frontend.client import (
    FrontendError,
    validate_api_url,
)
from scripts import docker_backend

ROOT = Path(__file__).resolve().parents[1]


class DockerConfigurationTests(unittest.TestCase):
    """Check privacy boundaries and the shared source-layout/cache contract."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = yaml.safe_load((ROOT / "compose.yaml").read_text())

    def test_loopback_ports_and_service_networking(self) -> None:
        services = self.config["services"]
        self.assertEqual(services["backend"]["ports"], ["127.0.0.1:8000:8000"])
        self.assertEqual(services["frontend"]["ports"], ["127.0.0.1:8501:8501"])
        self.assertEqual(services["frontend"]["depends_on"], {
            "backend": {"condition": "service_healthy"},
        })
        self.assertIn("http://backend:8000", services["frontend"]["environment"]["PDF_QA_API_URL"])
        for service in services.values():
            self.assertEqual(service["networks"], ["app"])
            self.assertNotIn("network_mode", service)
            self.assertNotIn("env_file", service)
            self.assertNotIn("privileged", service)

    def test_gpu_backend_and_volume_without_host_mounts(self) -> None:
        backend, frontend = (self.config["services"][key] for key in ("backend", "frontend"))
        self.assertEqual(backend["deploy"]["resources"]["reservations"]["devices"], [
            {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]},
        ])
        self.assertEqual(backend["volumes"], ["model_cache:/app/hf_cache"])
        self.assertEqual(set(self.config["volumes"]), {"model_cache"})
        self.assertNotIn("volumes", frontend)
        self.assertNotIn("deploy", frontend)
        self.assertEqual(frontend["image"], backend["image"])
        self.assertEqual(backend["platform"], "linux/amd64")

    def test_healthcheck_does_not_import_models(self) -> None:
        check = self.config["services"]["backend"]["healthcheck"]["test"]
        self.assertEqual(check[:3], ["CMD", "python", "-c"])
        with patch("urllib.request.urlopen") as opened:
            exec(compile(check[3], "<healthcheck>", "exec"), {})
        opened.assert_called_once_with("http://127.0.0.1:8000/health", timeout=3)

    def test_build_uses_allowlisted_sources_and_runtime_cache(self) -> None:
        dockerfile = (ROOT / "Dockerfile").read_text()
        copies = [line for line in dockerfile.splitlines() if line.startswith("COPY ")]
        self.assertEqual(copies, [
            "COPY pyproject.toml README.md ./", "COPY src/ ./src/", "COPY scripts/ ./scripts/",
        ])
        self.assertIn("PYTHONPATH=/app/src", dockerfile)
        self.assertIn("HF_HOME=/app/hf_cache", dockerfile)
        self.assertIn("USER app", dockerfile)
        self.assertIn("--index-url https://download.pytorch.org/whl/cu128", dockerfile)
        self.assertNotIn("snapshot_download", dockerfile)
        self.assertNotIn("from_pretrained", dockerfile)
        self.assertEqual(docker_backend.CACHE_DIR, ROOT / "hf_cache")

    def test_build_context_defaults_to_denied(self) -> None:
        rules = [line for line in (ROOT / ".dockerignore").read_text().splitlines()
                 if line and not line.startswith("#")]
        self.assertEqual(rules[0], "**")
        self.assertEqual({rule for rule in rules if rule.startswith("!")}, {
            "!Dockerfile", "!pyproject.toml", "!README.md", "!src/", "!src/**",
            "!scripts/", "!scripts/**",
        })
        for artifact in [".env", ".env.*", ".venv", "data", "datasets", "hf_cache",
                         "logs", "*.pdf", "*.safetensors", "*.bin", "*.faiss", "*.index"]:
            self.assertIn("**/" + artifact, rules)


class DockerStartupTests(unittest.TestCase):
    """Exercise startup with fake imports so nothing loads or downloads."""

    def test_runtime_snapshots_use_cache_and_omit_alternate_weights(self) -> None:
        download = Mock()
        with patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(snapshot_download=download)}):
            docker_backend.prepare_models(Path("synthetic-cache"))
        self.assertEqual(download.call_count, 3)
        self.assertEqual([call.kwargs["repo_id"] for call in download.call_args_list],
                         list(docker_backend.MODEL_IDS))
        for call in download.call_args_list:
            self.assertEqual(call.kwargs["cache_dir"], "synthetic-cache")
            patterns = call.kwargs["allow_patterns"]
            for name in ["model.safetensors", "model-00001-of-00002.safetensors",
                         "tokenizer.json", "vocab.txt", "1_Pooling/config.json"]:
                self.assertTrue(any(fnmatch.fnmatchcase(name, p) for p in patterns))
            for name in ["pytorch_model.bin", "model.onnx", "private.pdf"]:
                self.assertFalse(any(fnmatch.fnmatchcase(name, p) for p in patterns))

    def test_no_cuda_fails_before_download_or_server(self) -> None:
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict("sys.modules", {"torch": fake}), \
                patch.object(docker_backend, "prepare_models") as prepare, \
                patch.object(docker_backend.os, "execvp") as execute:
            with self.assertRaisesRegex(RuntimeError, "Container CUDA is unavailable"):
                docker_backend.main()
        prepare.assert_not_called()
        execute.assert_not_called()

    def test_cached_start_can_skip_preparation_and_execs_single_worker(self) -> None:
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        for enabled in ("0", "1"):
            with self.subTest(prepare_models=enabled), \
                    patch.dict("sys.modules", {"torch": fake}), \
                    patch.dict(os.environ, {"PDF_QA_PREPARE_MODELS": enabled}), \
                    patch.object(docker_backend, "prepare_models") as prepare, \
                    patch.object(docker_backend.os, "execvp") as execute:
                docker_backend.main()
                self.assertEqual(prepare.call_count, int(enabled))
                command = execute.call_args.args[1]
                self.assertEqual(command[command.index("--workers") + 1], "1")
                self.assertIn("--no-access-log", command)


class DockerFrontendTests(unittest.TestCase):
    def test_service_name_requires_explicit_opt_in(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_ALLOW_DOCKER_BACKEND": "0"}):
            with self.assertRaises(FrontendError):
                validate_api_url("http://backend:8000")
        with patch.dict(os.environ, {"PDF_QA_ALLOW_DOCKER_BACKEND": "1"}):
            self.assertEqual(validate_api_url("http://backend:8000/"), "http://backend:8000")
            self.assertEqual(validate_api_url("http://127.0.0.1:8000"), "http://127.0.0.1:8000")
            for url in ["http://backend.example", "http://192.168.1.2:8000",
                        "http://backend:8000/ask", "http://user:placeholder@backend:8000",
                        "https://backend:8000", "http://backend:8000?token=placeholder"]:
                with self.subTest(origin="rejected"), self.assertRaises(FrontendError):
                    validate_api_url(url)


if __name__ == "__main__":
    unittest.main()
