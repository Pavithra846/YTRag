from unittest.mock import Mock

from langchain_core.messages import AIMessage

from src.search import RAGSearch


def test_generate_document_summary_handles_text_blocks():
    rag = RAGSearch.__new__(RAGSearch)
    rag.Geminillm = Mock(
        invoke=Mock(
            return_value=AIMessage(
                content=[{"type": "text", "text": "  Document summary  "}]
            )
        )
    )
    rag.get_document_chunks = Mock(return_value=["Intermediate summary"])

    summary = rag.generate_document_summary("document-id")

    assert summary == "Document summary"
