import unittest

from retriever import HealthRetriever, QueryIntent


class GenericBypassTests(unittest.TestCase):
    def test_should_skip_generic(self) -> None:
        intent = QueryIntent(
            intent_type="generic",
            is_document_grounded=False,
            is_structured=False,
            needs_guidelines=False,
            needs_factsheets=False,
            route_label="generic",
            sub_queries=["what is herd immunity?"],
        )
        self.assertTrue(HealthRetriever.should_skip_retrieval(intent))

    def test_should_not_skip_topic(self) -> None:
        intent = QueryIntent(
            intent_type="topic",
            is_document_grounded=False,
            needs_guidelines=True,
            needs_factsheets=True,
            route_label="hybrid",
        )
        self.assertFalse(HealthRetriever.should_skip_retrieval(intent))

    def test_should_not_skip_document_grounded(self) -> None:
        intent = QueryIntent(
            intent_type="generic",
            is_document_grounded=True,
            needs_guidelines=False,
            needs_factsheets=False,
            route_label="generic",
        )
        self.assertFalse(HealthRetriever.should_skip_retrieval(intent))

    def test_should_not_skip_manual_doc_type(self) -> None:
        intent = QueryIntent(
            intent_type="generic",
            is_document_grounded=False,
            needs_guidelines=True,
            needs_factsheets=False,
            route_label="manual",
        )
        self.assertFalse(HealthRetriever.should_skip_retrieval(intent))

    def test_normalize_generic_routing(self) -> None:
        intent = QueryIntent(
            intent_type="generic",
            is_document_grounded=False,
            needs_guidelines=True,
            needs_factsheets=True,
            route_label="ambiguous",
        )
        normalized = HealthRetriever._normalize_intent_routing(intent)
        self.assertFalse(normalized.needs_guidelines)
        self.assertFalse(normalized.needs_factsheets)
        self.assertEqual(normalized.route_label, "generic")


if __name__ == "__main__":
    unittest.main()
