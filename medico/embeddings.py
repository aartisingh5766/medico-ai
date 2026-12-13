"""Embedding model factory (HuggingFace sentence-transformers, runs on CPU)."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from medico.config import settings


@lru_cache(maxsize=1)
def get_embeddings(model_name: str | None = None) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name or settings.embedding_model,
        model_kwargs={"device": "cpu"},
        # Normalised vectors make FAISS L2 distance rank results the same as cosine similarity.
        encode_kwargs={"normalize_embeddings": True},
    )
