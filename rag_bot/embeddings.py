"""Embedding encoder. The same instance is used for indexing and for search."""
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from .config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    # E5 models are trained with "query: " / "passage: " prefixes.
    # Vectors are normalized so the FAISS inner product equals cosine similarity.
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "prompt": "passage: "},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": "query: "},
    )
