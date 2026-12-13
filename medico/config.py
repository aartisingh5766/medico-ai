"""Runtime settings, read once from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    pdf_dir: Path = Path(os.getenv("PDF_DIR", "data/pdfs"))
    vectorstore_dir: Path = Path(os.getenv("VECTORSTORE_DIR", "vectorstore"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    llm_repo_id: str = os.getenv("LLM_REPO_ID", "mistralai/Mistral-7B-Instruct-v0.3")
    llm_temperature: float = _float("LLM_TEMPERATURE", 0.1)
    llm_max_new_tokens: int = _int("LLM_MAX_NEW_TOKENS", 512)
    chunk_size: int = _int("CHUNK_SIZE", 1000)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 150)
    top_k: int = _int("TOP_K", 4)


settings = Settings()
