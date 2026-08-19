"""
Embeds transcript chunks and builds a FAISS vector store so we can
retrieve the most relevant chunks for a user's question (the "R" in RAG).

Uses a local sentence-transformers model for embeddings, so this runs
without an embeddings API key or per-call embedding cost — only the
generation step calls out to Groq.
"""

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from src.chunking import TranscriptChunk

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings_cache: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Lazily instantiates (and caches) the embedding model."""
    global _embeddings_cache
    if _embeddings_cache is None:
        _embeddings_cache = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _embeddings_cache


def build_vector_store(chunks: list[TranscriptChunk], video_id: str) -> FAISS:
    """
    Converts transcript chunks into LangChain Documents (with timestamp
    metadata preserved) and indexes them in an in-memory FAISS store.
    """
    documents = [
        Document(
            page_content=chunk.text,
            metadata={"video_id": video_id, "start": chunk.start, "end": chunk.end},
        )
        for chunk in chunks
        if chunk.text.strip()
    ]

    if not documents:
        raise ValueError("No transcript content to index.")

    return FAISS.from_documents(documents, get_embeddings())
