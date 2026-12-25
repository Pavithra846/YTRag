from src.search import RAGSearch
from src.chat_service import ChatService
class HallucinationTest:
        chat_service = ChatService()
        chat_service.rags = RAGSearch(store, history)
        def check_hallucination(context, answer):
        
            prompt = f"""
            Evaluate whether the answer is supported
            by the provided context.
        
            Context:
            {context}
        
            Answer:
            {answer}
        
            Return:
            - grounded
            - not_grounded
            """
        
            result = llm.invoke(prompt)
        
            return result.content.strip()