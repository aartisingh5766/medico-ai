from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a minimal text-only PDF (one list of lines per page) without extra dependencies."""
    objects: list[bytes] = []
    page_ids = []
    font_id = 3
    next_id = 4
    page_objs: dict[int, bytes] = {}
    for lines in pages:
        content_id, page_id = next_id, next_id + 1
        next_id += 2
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 780 Td"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        page_objs[content_id] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
        page_objs[page_id] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
            b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>" % (font_id, content_id)
        )
        page_ids.append(page_id)

    kids = " ".join(f"{i} 0 R" for i in page_ids).encode()
    all_objs = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids)),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        **page_objs,
    }
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for num in sorted(all_objs):
        offsets[num] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (num, all_objs[num])
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(all_objs) + 1)
    for num in sorted(all_objs):
        out += b"%010d 00000 n \n" % offsets[num]
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(all_objs) + 1, xref)
    path.write_bytes(bytes(out))
    return path


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=64)


@pytest.fixture
def pdf_dir(tmp_path: Path) -> Path:
    d = tmp_path / "pdfs"
    d.mkdir()
    make_pdf(
        d / "hypertension.pdf",
        [
            [
                "Hypertension Guideline",
                "Hypertension is diagnosed when blood pressure is 140/90 mmHg or higher",
                "on repeated measurements.",
            ],
            [
                "First-line treatment includes ACE inhibitors such as lisinopril,",
                "calcium channel blockers and thiazide diuretics.",
            ],
        ],
    )
    make_pdf(
        d / "diabetes.pdf",
        [["Type 2 diabetes is diagnosed when HbA1c is 6.5 percent or higher.", "Metformin is first-line."]],
    )
    return d
