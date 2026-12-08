
from src.search import RAGSearch
class nodes:
    
    def classify_question(self, state, rags):
        rag = rags[state["chat_id"]]
        question = state["question"].lower()    
        return rag.Identify_question_type(question)
    
    
    def route_question(self, state):
        return state["question_type"]
    
    
    def normal_rag_node(self, state, rags):

        rag = rags[state["chat_id"]]
        result = rag.Search_and_summarize(
            state["question"],
            top_k=3
        )
    
        return {
            "answer": result["answer"],
            "sources": result["sources"]
        }
    
    
    def topic_summary_node(self, state, rags):
        rag = rags[state["chat_id"]]
        question = state["question"].lower()
        topic = rag.extract_topic(question)
        result = rag.topic_summary_retrieval_Search(topic, 15 )
        return {
        "answer": result["answer"],
        "sources": result["sources"]
}
    
    def document_summary_node(self, state, chat_service):
        rag = chat_service.rags[state["chat_id"]]
        store = chat_service.stores[state["chat_id"]]
        document_id = chat_service.identify_document(
            state["chat_id"],
            state["question"]
        )

        if document_id is None:
            return {
                "answer": "Please specify which document to summarize."
            }

        summary = rag.generate_document_summary(document_id)

        return {"answer": summary}