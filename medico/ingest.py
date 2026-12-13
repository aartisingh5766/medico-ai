"""Ingestion pipeline: clinical PDFs -> overlapping chunks -> embeddings -> FAISS index.

Usage:
    python -m medico.ingest                 # index every PDF in PDF_DIR
    python -m medico.ingest --pdf-dir docs  # index a different folder
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from medico.config import settings

log = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """Normalise whitespace and re-join words hyphenated across PDF line breaks."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdfs(pdf_dir: Path) -> list[Document]:
    """Load every PDF page as a Document tagged with its file name and 1-based page number."""
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir.resolve()}")

    pages: list[Document] = []
    for pdf in pdfs:
        for page in PyPDFLoader(str(pdf)).load():
            content = clean_text(page.page_content)
            if not content:
                continue  # scanned or blank page
            pages.append(
                Document(
                    page_content=content,
                    metadata={"source": pdf.name, "page": int(page.metadata.get("page", 0)) + 1},
                )
            )
        log.info("Loaded %s", pdf.name)
    return pages


def split_documents(
    docs: list[Document], chunk_size: int | None = None, chunk_overlap: int | None = None
) -> list[Document]:
    """Split pages into overlapping chunks so context is not lost at chunk borders."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=settings.chunk_overlap if chunk_overlap is None else chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def build_vectorstore(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    return FAISS.from_documents(chunks, embeddings)


def run(pdf_dir: Path, out_dir: Path, embeddings: Embeddings | None = None) -> FAISS:
    if embeddings is None:
        from medico.embeddings import get_embeddings

        embeddings = get_embeddings()

    pages = load_pdfs(pdf_dir)
    chunks = split_documents(pages)
    store = build_vectorstore(chunks, embeddings)
    out_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(out_dir))
    log.info("Indexed %d pages as %d chunks into %s", len(pages), len(chunks), out_dir)
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Medico AI FAISS index from PDFs.")
    parser.add_argument("--pdf-dir", type=Path, default=settings.pdf_dir)
    parser.add_argument("--out", type=Path, default=settings.vectorstore_dir)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.pdf_dir, args.out)


if __name__ == "__main__":
    main()
