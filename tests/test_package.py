"""Lightweight package metadata smoke test; no third-party dependencies."""

import unittest

from agentic_llm_research_assistant import __version__


class PackageTests(unittest.TestCase):
    """Verify the scaffold exposes its initial version."""

    def test_version(self) -> None:
        """Keep package metadata consistent with the initial release."""
        self.assertEqual(__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
