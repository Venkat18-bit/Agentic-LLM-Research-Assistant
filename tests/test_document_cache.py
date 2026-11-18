"""One-entry document-cache publication and eviction tests without models."""

import unittest
from unittest.mock import Mock

from agentic_llm_research_assistant.api.document_cache import DocumentCache


class DocumentCacheTests(unittest.TestCase):
    def test_replacement_evicts_previous_document(self) -> None:
        cache = DocumentCache()
        first, second, rebuilt = object(), object(), object()
        prepare = Mock(side_effect=[first, second, rebuilt])
        self.assertIs(cache.get(("hash-a", "a.pdf"), prepare), first)
        self.assertIs(cache.get(("hash-b", "b.pdf"), prepare), second)
        self.assertIs(cache.get(("hash-a", "a.pdf"), prepare), rebuilt)
        self.assertEqual(prepare.call_count, 3)

    def test_failed_preparation_does_not_replace_last_success(self) -> None:
        cache = DocumentCache()
        prepared = object()
        cache.get(("hash-a", "a.pdf"), lambda: prepared)
        failing = Mock(side_effect=ValueError("synthetic invalid PDF"))
        with self.assertRaises(ValueError):
            cache.get(("hash-b", "b.pdf"), failing)
        unused = Mock()
        self.assertIs(cache.get(("hash-a", "a.pdf"), unused), prepared)
        unused.assert_not_called()


if __name__ == "__main__":
    unittest.main()
