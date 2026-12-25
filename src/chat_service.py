import json
from pathlib import Path
from typing import Any, List
from uuid import UUID, uuid4

from src.chat_history import ChatHistory
from src.search import RAGSearch
from src.vectorstore import Faissvectorestore
from src.data_loader import Load_all_documents

import shutil
import hashlib
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader

from langchain_core.documents import Document
from graph.workflow import build_graph

class ChatService:
    def __init__(self, storage_dir: str = "chat_data"):
        self.storage_dir = Path(storage_dir).resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.stores: dict[str, Faissvectorestore] = {}
        self.rags: dict[str, RAGSearch] = {}
        self.graph = build_graph(self)

    def _normalize_chat_id(self, chat_id: str) -> str:
        # Validating the ID also prevents it being used as a path traversal string.
        return str(UUID(chat_id))

    def create_chat(self) -> str:
        chat_id = str(uuid4())
        chat_dir = self.storage_dir / chat_id
        (chat_dir / "uploads").mkdir(parents=True)
        return chat_id
    
    def _get_store(self, chat_id: str, require_existing_index: bool = False,) -> Faissvectorestore:
        chat_id = self._normalize_chat_id(chat_id)

        if chat_id in self.stores:
            store = self.stores[chat_id]
        else:
            store_dir = self.storage_dir / chat_id / "faiss_store"
            store = Faissvectorestore(persist_dir=str(store_dir))

            if store.exists():
                store.load()
            elif require_existing_index:
                raise FileNotFoundError(
                    f"No saved vector store for chat {chat_id}"
                )

            self.stores[chat_id] = store

        if require_existing_index and store.index is None:
            raise FileNotFoundError(
                f"No documents have been indexed for chat {chat_id}"
            )

        return store

    def add_documents(self, chat_id: str, documents: list[Any]) -> None:
        if not documents:
            raise ValueError("No documents were provided.")

        store = self._get_store(chat_id)
        # Pass only newly uploaded documents, not every old upload again.
        
        store.build_from_documents(documents)

        # If this chat's RAG wrapper already exists, it uses the updated store.
        self.rags.pop(self._normalize_chat_id(chat_id), None)

    def load_chat(self, chat_id: str) -> None:
        chat_id = self._normalize_chat_id(chat_id)
        self._get_store(chat_id, require_existing_index=True)

    def ask(self, chat_id: str, question: str, doc_id: str| None) -> dict:
        chat_id = self._normalize_chat_id(chat_id)

        if chat_id not in self.rags:
            store = self._get_store(chat_id, require_existing_index=True)
            chat_dir = self.storage_dir / chat_id

            history_file = chat_dir / "chat_history.json"
            
            history = ChatHistory(
                max_messages=10,
                history_file=history_file
            )
            self.rags[chat_id] = RAGSearch(store, history)

        result = self.graph.invoke({
        "chat_id": chat_id,
        "question": question,
        "question_type": "",
        "context": None,
        "summaries": [],
        "answer": None,
        "sources":None,
        "document_id":doc_id
        })
        
        node_output = {
        "answer": result.get("answer") or "",
        "sources": result.get("sources") or []
    }

        print("[DEBUG] Node output:", node_output)
        return node_output
    def upload_documents(
        self, chat_id: str, uploaded_files: list[tuple[Path, str]]
    ) -> int:

        chat_id = self._normalize_chat_id(chat_id)
    
        upload_dir = self.storage_dir / chat_id / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.storage_dir / chat_id  / "uploaded_files.json"
        if manifest_path.exists():
            try:
                with open(manifest_path, "r") as f:
                    indexed_files = json.load(f)

                if not isinstance(indexed_files, dict):
                    raise ValueError("Invalid uploaded files manifest.")

            except json.JSONDecodeError as e:
                raise ValueError(
                    "The uploaded files manifest is corrupted."
                ) from e

        else:
            indexed_files = {}

        new_files: list[tuple[Path, str, str]] = []
        new_records = {}
        pending_hashes = set()
        copied_files = []

        for file_path, original_filename in uploaded_files:

            file_path = Path(file_path)

            if not file_path.is_file():
                print(f"[WARNING] File not found: {file_path}")
                continue

            if file_path.suffix.lower() not in [".pdf", ".txt", ".md"]:
                print(f"[WARNING] Unsupported file: {original_filename}")
                continue

            # Calculate content hash
            file_hash = self.get_file_hash(file_path)

            # Check whether identical content was already indexed
            if file_hash in indexed_files or file_hash in pending_hashes:
                print(f"[INFO] Duplicate file skipped: {original_filename}")
                continue

            destination = upload_dir / original_filename
            documeny_id = str(uuid4())
            counter = 1
            while destination.exists():
                destination = upload_dir / f"{file_path.stem}_{counter}{file_path.suffix}"
                counter += 1
            else:
                shutil.copy2(file_path, destination)
                copied_files.append(destination)

            new_files.append((destination, original_filename, documeny_id))
            new_records[file_hash] = {
                "file_name": destination.name,
                "original_name": original_filename,
                "document_id": documeny_id
            }
            pending_hashes.add(file_hash)
        if not new_files:
            return 0
        
        try:
            # Load only newly uploaded files
            documents = Load_all_documents(new_files)

            if not documents:
                raise ValueError("No documents found.")

            self.add_documents(chat_id, documents)

            indexed_files.update(new_records)

            temp_manifest = manifest_path.with_suffix(".tmp")

            with open(temp_manifest, "w") as f:
                json.dump(indexed_files, f, indent=4)
            
            temp_manifest.replace(manifest_path)

        except Exception:
            # Remove files copied during this upload attempt
            for file_path in copied_files:
                if file_path.exists():
                    file_path.unlink()

            raise

        return len(new_files)


    def get_file_hash(self, file_path: Path) -> str:

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(8192), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    def identify_document(self, chat_id: str, question: str):
        
        documents = self.get_uploaded_documents(chat_id)
    
        if not documents:
            return None
    
        # Only one uploaded document
        if len(documents) == 1:
            return documents[0]["document_id"]
    
        # Multiple uploaded documents
        matches = [
            doc for doc in documents
            if doc["file_name"].lower() in question.lower()
        ]
    
        if len(matches) == 1:
            return matches[0]["document_id"]
    
        if len(matches) > 1:
            return None  # Ambiguous request
    
        return None

    def get_uploaded_documents(self, chat_id: str):

        chat_id = self._normalize_chat_id(chat_id)

        manifest_path = (
            self.storage_dir / chat_id / "uploaded_files.json"
        )

        if not manifest_path.exists():
            return []

        with open(manifest_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        
        return list(data.values())

    def get_all_document_chunks(self, faiss_store, document_id):
    
            chunks = []
    
            # Get all document IDs stored inside FAISS
            for docstore_id in faiss_store.index_to_docstore_id.values():
    
                # Retrieve the actual document chunk
                chunk = faiss_store.docstore.search(docstore_id)
    
                # Check whether it belongs to the selected PDF
                if isinstance(chunk, Document):
    
                    if chunk.metadata.get("document_id") == document_id:
                        chunks.append(chunk)
    
            return chunks



    
    def get_requested_importance(self, question):

        question = question.lower()

        importance_levels = [
            "very high",
            "high",
            "moderate",
            "low"
        ]

        for level in importance_levels:
            if level in question:
                return level.title()

        return None

    
    def filter_questions(self, questions, importance):
    
        # If no specific importance is requested,
        # return High and Very High questions by default.
        if importance is None:
            return [
                question for question in questions
                if question["importance"] in ["High", "Very High"]
            ]
    
        # Filter questions by the requested importance
        return [
            question for question in questions
            if question["importance"].lower() == importance.lower()
        ]

