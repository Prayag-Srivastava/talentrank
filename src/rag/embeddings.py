"""
Embedding setup — using HuggingFace (free, local).

Since Groq doesn't provide embeddings, we use HuggingFace's 
sentence-transformers. The model downloads once (~80MB) then runs locally.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from src.config import EMBEDDING_MODEL


def get_embeddings():
    """
    Get the embedding model (HuggingFace, local).
    
    First run will download ~80MB model. Subsequent runs use cache.
    Produces 384-dimensional vectors.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # Change to "cuda" if you have GPU
        encode_kwargs={"normalize_embeddings": True},
    )


def get_huggingface_embeddings():
    """Alias for backward compatibility."""
    return get_embeddings()