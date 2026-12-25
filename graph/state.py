from typing import TypedDict, Annotated, Optional, Any
import operator


class RAGState(TypedDict):

    # User input
    chat_id: str
    question: str

    # Classification
    question_type: str

    # Retrieval
    context: Optional[str]

    # Document summarization
    summaries: Annotated[list[str], operator.add]

    # Final response
    answer: Optional[Any]

    sources: Optional[list]

    document_id : Optional[str]