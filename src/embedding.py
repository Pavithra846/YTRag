
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from pathlib import Path
from typing import List, Any
import numpy as np
from src.data_loader import Load_all_documents


class EmbeddingPipeline:
    """Handles document embedding generation using SentenceTransformer"""
    def __init__(self, model: SentenceTransformer, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initializing the embedding manager
        Args: 

            model name: Hugging face name for sentence embeddings
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = model
        print(f"[INFO] Loading embedding model:{model}")

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size = self.chunk_size,
            chunk_overlap = self.chunk_overlap,
            length_function = len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"chunk_{index + 1}"
        print(f"[INFO] Split {len(documents)} documents into {len(chunks)}")
        return chunks

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        #print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        #print(f"[INFO] embedding Shape: {embeddings.shape}")
        return embeddings

   
