from pathlib import Path

import pytest
from langchain_core.documents import Document

from medico.chain import load_vectorstore
from medico.ingest import clean_text, load_pdfs, run, split_documents


def test_clean_text_joins_hyphenated_words_and_collapses_spaces():
    assert clean_text("hyper-\ntension   is\n\n\n\ncommon ") == "hypertension is\n\ncommon"


def test_load_pdfs_tags_source_and_one_based_page(pdf_dir: Path):
    pages = load_pdfs(pdf_dir)
    assert [(p.metadata["source"], p.metadata["page"]) for p in pages] == [
        ("diabetes.pdf", 1),
        ("hypertension.pdf", 1),
        ("hypertension.pdf", 2),
    ]
    assert "lisinopril" in pages[2].page_content


def test_load_pdfs_raises_on_empty_folder(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_pdfs(tmp_path)


def test_split_documents_overlaps_and_keeps_metadata():
    text = " ".join(f"sentence{i}." for i in range(200))
    chunks = split_documents([Document(page_content=text, metadata={"source": "a.pdf", "page": 3})], 200, 50)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "a.pdf" and c.metadata["page"] == 3 for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))
    # consecutive chunks share text because of the overlap
    tail = chunks[0].page_content.split()[-1]
    assert tail in chunks[1].page_content


def test_run_builds_index_that_can_be_reloaded(pdf_dir: Path, tmp_path: Path, embeddings):
    pytest.importorskip("faiss", exc_type=ImportError)
    out = tmp_path / "store"
    run(pdf_dir, out, embeddings=embeddings)
    assert (out / "index.faiss").exists()

    store = load_vectorstore(out, embeddings=embeddings)
    assert len(store.index_to_docstore_id) == 3
    hits = store.similarity_search("anything", k=2)
    assert len(hits) == 2 and all("source" in h.metadata for h in hits)


def test_load_vectorstore_explains_missing_index(tmp_path: Path, embeddings):
    with pytest.raises(FileNotFoundError, match="medico.ingest"):
        load_vectorstore(tmp_path, embeddings=embeddings)
