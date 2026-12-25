from sys import exception

from h11 import Response
from src.response_evaluator  import ResponseEvaluator
from langchain_core.decisions import Question
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv
import re
import json
import time
import hashlib
from pathlib import Path
import traceback

from opentelemetry import context

load_dotenv()
import json

class RAGSearch:
    def __init__(self, Vectorstore, chat_history):
        self.map_llm_model = "gemini-3.5-flash-lite"
        self.llm_model = "openai/gpt-oss-20b"
        self.vectorstore = Vectorstore
        self.chat_history = chat_history
        self.conversation_state = {
        "active_topics": [],
        "available_topics": [],
        "unavailable_topics": [],
        "last_topic": None
        }
        GROQ_API_KEY  = os.getenv("GROQ_API_KEY")    
        GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY")
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your environment or .env file."
            )
        if not GEMINI_API_KEY:
                    raise RuntimeError(
                        "GEMINI_API_KEY is not set. Add it to your environment or .env file."
                    )
        self.llm = ChatGroq(groq_api_key=GROQ_API_KEY , model_name=self.llm_model)
        self.Geminillm = ChatGoogleGenerativeAI(google_api_key=GEMINI_API_KEY, model=self.map_llm_model)
        self.evaluator = ResponseEvaluator(self.llm)
        print(f"[INFO] Groq LLM initialized: {self.llm}")
        
        
        print("[INFO] Ollama Map LLM initialized: qwen3:8b")
    def Search_and_summarize(self, query: str, top_k =3):
        #reteriver the context
        try:
           
            if not self.needs_query_analysis(query):
                questions = [query]
                ambiguous = False

            else:
                (ambiguous, questions)=self.query_rewriting_reterival(query, top_k)
            if ambiguous:
                return {
                    "answer": "Your question is ambiguous. Could you clarify what 'it' refers to?",
                    "sources": []
                }   
            if not questions:
                questions = [query]
            # --------------------------------------------------
            # 3. Retrieve results for each question
            # --------------------------------------------------
            available_questions = []
            unavailable_questions = []
            all_results = []
            for question in questions:
                results = self.vectorstore.query(
                    question,
                    top_k=top_k
                )
                print(f"[DEBUG] Question: {question}")
                print(f"[DEBUG] Retrieved results: {len(results)}")
                for i, r in enumerate(results):
                    print(
                        f"[DEBUG] Result {i+1}: "
                        f"page={r['metadata'].get('page')} "
                        f"score={r.get('score')}"
                    )
                if results:
                    available_questions.append(question)
                    all_results.extend(results)
                else:
                    unavailable_questions.append(question)
            # Deduplicate retrieved chunks
            unique_results = []
            seen_chunks = set()
    
            for result in all_results:
                metadata = result.get("metadata", {})
    
                key = (
                    metadata.get("document_id"),
                    metadata.get("chunk_id")
                )
    
                if key not in seen_chunks:
                    seen_chunks.add(key)
                    unique_results.append(result)
    
            print(
                f"[INFO] Retrieved: {len(all_results)}, "
                f"Unique: {len(unique_results)}, "
                f"Duplicates removed: {len(all_results) - len(unique_results)}"
            )
    
            all_results = unique_results
            self.update_conversation_state(
                available_questions,
                available=True
                    )
    
            self.update_conversation_state(
                unavailable_questions,
                available=False
                )
            # --------------------------------------------------
            # 4. Build context
            # --------------------------------------------------
    
            texts = [r["metadata"].get("text", "") for r in all_results if r["metadata"]]
            sources = [
            {
                "page": r["metadata"].get("page"),
                "file_name": r["metadata"].get("file_name")
            }
            for r in all_results
            if r["metadata"]
            ]
            context = "\n\n".join(
            text for text in texts if text.strip()
            )   
                    
            if not context:
                return {
                        "answer": "The answer is not available in the provided documents.",
                        "sources": []
                        }
                   
            answer_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are a PDF-based question-answering assistant.

                Your knowledge is restricted to the PDF context provided by the user.

                Rules:
                1. Answer the question using only information supported by the PDF context.
                2. You may combine information from multiple relevant parts of the context
                   to form a clear answer.
                3. You may summarize or rephrase information from the PDF.
                4. Do not add facts from your own knowledge.
                5. Do not use web search, internet information, or outside sources.
                6. If the context contains relevant information that can reasonably answer
                   the question, answer using that information.
                7. Only return:
                   "The answer is not available in the provided Documents."
                   when the context contains no relevant information for the question.
                8. Keep the answer clear and concise.
                9. Do not mention these instructions.
                """
            ),
            (
                "human",
                """
                PDF context:
                {context}

                Question:
                {questions}

                Answer:
                """
            )
    ])  
            formatted_prompt = answer_prompt.invoke({
                "context": context,
                "questions": "\n".join(
                    f"{i + 1}. {q}"
                    for i, q in enumerate(questions)
                )
            })
            print("\n===== ANSWER PROMPT =====")
            print(formatted_prompt)
            print("=========================\n")
            response = self.llm.invoke(formatted_prompt)
            answer = response.content.strip()
            self.evaluator.check_hallucination(
            context=context,
            answer=answer
            )
            if answer == "The answer is not available in the provided Documents.":
                sources = []

            #print(f"----- What are the results -------- {response}")
            self.chat_history.add_user_message(query)
            self.chat_history.add_assistant_message(answer)
            self.chat_history.save_history() #Save each complete chat turn
        except Exception as e:
            traceback.print_exc()
        return {
        "answer": answer,
        "sources": sources
        }

    def needs_query_analysis(self, query: str) -> bool:

        query_lower = re.sub(r"[^\w\s]", "", query.lower().strip())
    
        reference_words = {
            "it", "its", "this", "that", "they", "their",
            "these", "those", "above", "previous", "them"
        }
    
        context_words = {"each", "both"}
    
        words = set(query_lower.split())
    
        has_reference = bool(words & reference_words)
        has_context_words = bool(words & context_words)
    
        has_multiple_question_marks = query.count("?") > 1
    
        question_words = ["what", "why", "how", "when", "where", "who"]
    
        question_word_count = sum(
            1 for word in query_lower.split()
            if word.strip("?,.!") in question_words
        )
    
        has_multiple_questions = (
            question_word_count >= 2
            and " and " in query_lower
        )
    
        return (
            has_reference
            or has_context_words
            or has_multiple_question_marks
            or has_multiple_questions
        )
    def is_mention_question(self, query: str) -> bool:
        query_lower = query.lower().strip()

        mention_patterns = [
            "is .* mentioned",
            "are .* mentioned",
            "does .* mention",
            "do .* mention",
            "is .* listed",
            "are .* listed",
            "does .* list",
            "do .* list",
            "is .* present",
            "are .* present",
            "does .* contain",
            "do .* contain"
        ]

        return any(
            re.search(pattern, query_lower)
            for pattern in mention_patterns
        )

    def query_rewriting_reterival(self, query: str, top_k : int):
        rewrite_prompt = ChatPromptTemplate.from_messages([
                    (
                    "system",
                    """
                    You are a query rewriting assistant for a PDF-based RAG system.
        
                    Your task is to rewrite the user's current question into clear,
                    standalone question(s) using the previous conversation and
                    conversation state.
        
                    Rules:
        
                    1. Use the previous conversation to understand references such as
                       "it", "this", "that", "they", "its", "each", "both", etc.
        
                    2. Use the conversation state to understand which topics are currently
                       active and whether those topics have relevant information available
                       in the PDF.
        
                    3. If the current question is already clear and standalone,
                       return it unchanged.
        
                    4. If the user introduces a new topic or concept, do NOT connect it
                       to the previous conversation. Treat it as a new standalone question.
        
                    5. If the current question contains a reference such as "it", "its",
                       "this", "that", "they", "each", or "both", resolve the reference
                       using the previous conversation and conversation state.
        
                    6. If the previous user question contained multiple topics, do not
                       automatically assume that a reference refers only to the last topic.
        
                    7. For words such as "each" or "both", identify all entities that
                       the user is referring to and create separate questions when needed.
        
                       Example:
                       Previous question:
                       "What is the difference between binary and counting semaphores?"
        
                       Current question:
                       "Give an example of each."
        
                       Output:
                       {{
                           "ambiguous": false,
                           "questions": [
                               "Give an example of a binary semaphore.",
                               "Give an example of a counting semaphore."
                           ]
                       }}
        
                    8. If the conversation contains:
                       "What is operating system and what is chunking?"
        
                       and the conversation state indicates that operating system is
                       available in the PDF while chunking is unavailable, then:
        
                       Current question:
                       "What is its usage?"
        
                       should resolve "its" to the relevant supported topic:
                       "operating system".
        
                    9. If a reference has multiple genuinely possible meanings and
                       conversation history and state cannot determine the intended
                       meaning, DO NOT GUESS.
        
                    10. If a reference is genuinely ambiguous, set "ambiguous" to true
                        and return an empty questions array.
        
                    11. If the current query contains multiple independent questions,
                        put each question as a separate item in the "questions" array.
        
                    12. Do NOT answer the question.
        
                    13. Do NOT add information from your own knowledge.
        
                    14. Do NOT use web search or internet information.
        
                    15. Return ONLY valid JSON.
        
                    16. The JSON must follow exactly this format:
        
                    {{
                        "ambiguous": false,
                        "questions": [
                            "standalone question 1"
                        ]
                    }}
        
                    17. For an ambiguous query, return:
        
                    {{
                        "ambiguous": true,
                        "questions": []
                    }}
        
                    18. Do not add explanations outside the JSON.
                    """
                    ),  
                (   
                    "human",
                    """
                    Previous conversation:
                    {chat_history}
        
                    Conversation state:
                    {conversation_state}
        
                    Current question:
                    {query}
        
                    Analyze the current question and return ONLY the required JSON.
                    """
                    )
                    ])  
        state_text = f"""
            Active topics: {self.conversation_state["active_topics"]}
            Available topics: {self.conversation_state["available_topics"]}
            Unavailable topics: {self.conversation_state["unavailable_topics"]}
            Last topic: {self.conversation_state["last_topic"]}
            """
        formatted_prompt = rewrite_prompt.invoke({
            "chat_history": self.chat_history.get_formatted_history(),
            "conversation_state": state_text,
            "query": query
        })
    
        response = self.llm.invoke(formatted_prompt)

        try:
            result = json.loads(response.content.strip())

            ambiguous = result.get("ambiguous", False)
            questions = result.get("questions", [])

        except json.JSONDecodeError:
            # Safe fallback
            ambiguous = False
            questions = [query]
        # Validate questions
        if not isinstance(questions, list):
            questions = [query]

        questions = [
            q.strip()
            for q in questions
            if isinstance(q, str) and q.strip()
        ]
        
        return (ambiguous, questions)
        

    def topic_summary_retrieval_Search(self, topic: str, top_k: int = 15):
        
        all_results = self.vectorstore.topic_summary_retrieval_context(topic,top_k)
      
        # Step 1: Remove duplicate chunks
        unique_results = {}

        for r in all_results:
            metadata = r.get("metadata") or {}
            text = metadata.get("text", "").strip()

            if text:
                unique_results[text] = r

        all_results = list(unique_results.values())

        # Step 2: Extract text
        texts = [
            r["metadata"]["text"]
            for r in all_results
        ]

        # Step 3: Extract unique sources
        sources = []
        seen_sources = set()

        for r in all_results:
            metadata = r["metadata"]

            source_key = (
                metadata.get("file_name"),
                metadata.get("page")
            )

            if source_key not in seen_sources:
                seen_sources.add(source_key)

                sources.append({
                    "page": metadata.get("page"),
                    "file_name": metadata.get("file_name")
                })

        # Step 4: Combine context
        context = "\n\n".join(texts)

        if not context:
            return {
                "answer": "The answer is not available in the provided documents.",
                "sources": []
            }

        # Step 5: Generate topic summary
        answer_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are an expert educational assistant specializing in
                summarizing technical topics from PDF documents.

                Your task is to generate a comprehensive and well-structured
                summary using only the provided PDF context.

                Rules:
                1. Use only information available in the context.
                2. Cover important concepts related to the requested topic.
                3. Organize the summary using meaningful headings.
                4. Explain concepts clearly and logically.
                5. Include definitions, components, workflows and examples
                   wherever available in the context.
                6. Avoid repeating information.
                7. Do not introduce external knowledge.
                8. Do not invent missing information.
                9. If the context contains only partial information,
                   summarize what is available.
                10. If no relevant information is available, return exactly:
                    "The answer is not available in the provided documents."

                Expected structure:
                - Topic Overview
                - Important Concepts
                - Components (if applicable)
                - Working / Workflow (if applicable)
                - Key Takeaways

                Include only relevant sections.
                """
            ),
            (
                "human",
                """
                Topic: {topic}

                Retrieved PDF Context:
                {context}

                Generate a comprehensive summary.
                """
            )
        ])

        formatted_prompt = answer_prompt.invoke({
            "topic": topic,
            "context": context
        })

        response = self.llm.invoke(formatted_prompt)

        answer = response.content.strip()

        if answer == "The answer is not available in the provided documents.":
            sources = []

        return {
            "answer": answer,
            "sources": sources
        }
    def extract_topic(self, question: str):

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are a topic extraction assistant.

                Extract the main technical topic from the user's request.

                Rules:
                1. Return only the topic name.
                2. Remove instructional phrases such as explain,
                   summarize, describe and teach me.
                3. Preserve the original technical meaning.
                4. Do not answer the user's question.
                5. Do not generate explanations.
                """
            ),
            (
                "human",
                "{question}"
            )
        ])

        formatted_prompt = prompt.invoke({
            "question": question
        })

        response = self.llm.invoke(formatted_prompt)

        return response.content.strip()
    
    def extract_mention_term(self, query: str) -> str:
        patterns = [
            r"is (.+?) mentioned in the document",
            r"are (.+?) mentioned in the document",
            r"does the document mention (.+?)",
            r"does the document list (.+?)",
            r"is (.+?) listed in the document",
            r"are (.+?) listed in the document",
        ]
    
        query_lower = query.lower().strip()
    
        for pattern in patterns:
            match = re.search(pattern, query_lower)
    
            if match:
                return match.group(1).strip()
    
        return ""
    def update_conversation_state(self, questions, available=True):
        for question in questions:
            topic = question.strip()

            if topic not in self.conversation_state["active_topics"]:
                self.conversation_state["active_topics"].append(topic)

            if available:
                if topic not in self.conversation_state["available_topics"]:
                    self.conversation_state["available_topics"].append(topic)

                if topic in self.conversation_state["unavailable_topics"]:
                    self.conversation_state["unavailable_topics"].remove(topic)

            else:
                if topic not in self.conversation_state["unavailable_topics"]:
                    self.conversation_state["unavailable_topics"].append(topic)

            self.conversation_state["last_topic"] = topic

    def new_chat(self):
        self.chat_history.clear()
    
    
    def Identify_question_type(self, question):

        prompt = ChatPromptTemplate.from_template("""
        You are a question classification assistant for a document-based RAG system.

        Your task is to identify the user's intent and classify the question
        into exactly one of these four categories:

        1. normal_rag:
           The user is asking a specific question, requesting an explanation,
           definition, comparison, or factual information from the documents.

        2. topic_summary:
           The user wants a summary or overview of a particular topic,
           concept, or subject covered in the documents.

        3. document_summary:
           The user wants a summary of the entire uploaded document,
           important points, chapter-wise summary, or overall document overview.

        4. importance_list:
           The user wants to list, extract, or filter questions from the
           document based on their importance rating.

           This includes requests for:
           - High-importance questions.
           - Very High-importance questions.
           - Questions with a specific importance rating.
           - All important questions grouped or filtered by importance.

        Instructions:
        - Understand the user's intent, not just individual keywords.
        - Return exactly one category.
        - Do not generate an answer to the user's question.
        - Do not explain your classification.
        - If the user asks to list or filter questions based on importance,
          classify it as importance_list.
        - If the user asks for important points or an overall document summary,
          classify it as document_summary unless they specifically request
          questions filtered by importance.
        - If the intent is unclear, default to normal_rag.

        Examples:

        User: What is Python?
        Output: normal_rag

        User: Explain inheritance in Python.
        Output: normal_rag

        User: Summarize the OOP concepts.
        Output: topic_summary

        User: Give me an overview of machine learning.
        Output: topic_summary

        User: Summarize this document.
        Output: document_summary

        User: Give me the important points from this PDF.
        Output: document_summary

        User: Explain this document chapter by chapter.
        Output: document_summary

        User: List all high-importance questions.
        Output: importance_list

        User: Show me very high-importance questions.
        Output: importance_list

        User: Give me all questions marked as High.
        Output: importance_list

        User: List questions based on their importance rating.
        Output: importance_list

        User question:
        {question}

        Return only the category name.
        """)

        formatted_prompt = prompt.invoke({
            "question": question
        })

        response = self.llm.invoke(formatted_prompt)

        question_type = response.content.strip()

        return {
            "question_type": question_type
        }


    def generate_document_summary(self, question: str, document_id: str):
        try:

            summaries = self.get_document_chunks(document_id)
            
            reduce_prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    """
                    You are an expert document summarization assistant.

                    Your task is to combine multiple intermediate summaries
                    into a final document summary according to the user's request.

                    Rules:
                    1. Read all intermediate summaries carefully.
                    2. Combine related concepts and information.
                    3. Remove duplicate and redundant information.
                    4. Preserve the most important technical details,
                       definitions, examples, and explanations.
                    5. Maintain the logical flow of the original document.
                    6. Do not introduce external knowledge or assumptions.
                    7. Follow the user's requested output format and length.
                    8. If the user requests a specific number of lines,
                       produce exactly that number of lines.
                    9. If the user requests a brief summary, avoid unnecessary details.
                    10. Return only the final summary.
                    11. Do not explain the summarization process.
                    """
                ),
                (
                    "human",
                    """
                    User request:
                    {question}

                    Intermediate summaries:
                    {summaries}

                    Generate the final summary based on the user's request.
                    """
                )
            ])          

            formatted_prompt = reduce_prompt.invoke({
                        "question": question,
                        "summaries": summaries
                    })

            response = self.Geminillm.invoke(formatted_prompt)
        except Exception as e:
            traceback.print_exc()
            
        return response.text.strip()


    def get_document_chunks(self, document_id):
        try:
            documents = self.vectorstore.document_summary_retrieval_context(document_id)
        except Exception as e:
            print(f"[ERROR] get_document_chunks failed: {e}")
            raise
        return self.map_summaries(documents)
    
    def map_summaries(self, documents, batch_size=10, checkpoint_path="map_checkpoint.json"):
        summaries = []

        checkpoint_file = Path(checkpoint_path)
        checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

        # Load previously completed summaries
        if checkpoint_file.exists():
            with open(checkpoint_file, "r", encoding="utf-8") as file:
                summaries = json.load(file)

            print(f"[INFO] Resuming from batch {len(summaries) + 1}")

        try:
            total_batches = (len(documents) + batch_size - 1) // batch_size

            for i in range(len(summaries), total_batches):

                start = i * batch_size
                batch = documents[start:start + batch_size]

                context = "\n\n".join(
                    item["text"] for item in batch
                )

                print(f"[INFO] Processing batch {i + 1}/{total_batches}")

                response = self.map_llm_calls(context)

                summaries.append(response)

                # Save completed summaries after every batch
                with open(checkpoint_file, "w", encoding="utf-8") as file:
                    json.dump(summaries, file, ensure_ascii=False, indent=4)

                print(f"[SUCCESS] Batch {i + 1}/{total_batches} saved.")

        except Exception as e:
            print(f"[ERROR] Map summarization failed: {e}")
            raise

        return summaries

    
    def map_llm_calls(self, context: str, max_retries: int = 3):
        self.map_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are an expert document summarization assistant.

                Summarize the provided document chunks into one clear
                and informative intermediate summary.

                Rules:
                1. Identify the main topics and important information.
                2. Preserve technical details, definitions and examples.
                3. Maintain the original meaning and context.
                4. Remove redundant information.
                5. Do not introduce external knowledge.
                6. Do not invent information.
                7. Return only the intermediate summary.
                """
            ),
            (
                "human",
                "Summarize the following document chunks:\n\n{context}"
            )
        ])

        context = context.replace("\xa0", " ")
        context = re.sub(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
            "",
            context
        )

        chain = self.map_prompt | self.Geminillm

        for attempt in range(max_retries):
            try:
                start_time = time.perf_counter()
                response = chain.invoke({"context": context})
                elapsed = time.perf_counter() - start_time

                print(f"[INFO] Batch {attempt + 1} took {elapsed:.2f} seconds")

                if not response.content:
                    raise ValueError("Gemini returned an empty summary.")

                return response.content

            except Exception as e:
                error_text = str(e).lower()
                status = getattr(e, "status_code", None)
                if status is None:
                    status = getattr(e, "code", None)

                retryable = (
                    status in (429, 500, 502, 503, 504)
                    or any(term in error_text for term in [
                        "429", "500", "502", "503", "504",
                        "resource_exhausted",
                        "service_unavailable",
                        "deadline_exceeded",
                        "timeout",
                        "timed out",
                        "connection reset",
                        "temporarily unavailable"
                    ])
                )

                if not retryable or attempt == max_retries - 1:
                    print(f"[ERROR] Gemini Map call failed: {e}")
                    raise

                wait_time = 2 ** attempt
                print(
                    f"[WARNING] Gemini request failed. "
                    f"Retrying in {wait_time} seconds "
                    f"({attempt + 1}/{max_retries})"
                )
                time.sleep(wait_time)

    
