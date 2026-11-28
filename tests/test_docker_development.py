"""Offline privacy boundaries for the opt-in Docker development override."""

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


class DockerDevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.override = yaml.safe_load((ROOT / "compose.dev.yaml").read_text())
        cls.base = yaml.safe_load((ROOT / "compose.yaml").read_text())

    def test_only_source_directories_are_mounted_read_only(self) -> None:
        expected = {
            "backend": {("./src", "/app/src"), ("./scripts", "/app/scripts")},
            "frontend": {("./src", "/app/src")},
        }
        self.assertEqual(set(self.override), {"services"})
        self.assertEqual(set(self.override["services"]), set(expected))
        for name, pairs in expected.items():
            mounts = self.override["services"][name]["volumes"]
            self.assertEqual(len(mounts), len(pairs))
            self.assertEqual({(m["source"], m["target"]) for m in mounts}, pairs)
            for mount in mounts:
                self.assertEqual(mount["type"], "bind")
                self.assertIs(mount["read_only"], True)
                self.assertEqual(mount["bind"], {"create_host_path": False})
                source = (ROOT / mount["source"]).resolve()
                self.assertTrue(source.is_relative_to(ROOT))
                self.assertTrue(source.is_dir())

    def test_no_override_of_image_gpu_cache_network_or_loopback_ports(self) -> None:
        # Limit override keys rather than implement an incomplete Compose merger.
        # Existing base configuration tests verify the inherited GPU/port values.
        self.assertEqual(set(self.override["services"]["backend"]), {"volumes", "environment"})
        self.assertEqual(set(self.override["services"]["frontend"]), {"volumes"})
        for name, service in self.override["services"].items():
            targets = {mount["target"] for mount in service["volumes"]}
            self.assertNotIn("/app/hf_cache", targets)
            self.assertNotIn("/app", targets)
            self.assertTrue(all(port.startswith("127.0.0.1:")
                                for port in self.base["services"][name]["ports"]))
        self.assertEqual(self.base["services"]["backend"]["volumes"],
                         ["model_cache:/app/hf_cache"])

    def test_trace_is_explicitly_configurable_and_defaults_off(self) -> None:
        self.assertEqual(self.override["services"]["backend"]["environment"],
                         {"PDF_QA_TRACE": "${PDF_QA_TRACE:-0}"})


if __name__ == "__main__":
    unittest.main()
