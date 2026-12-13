from langchain_core.documents import Document

from medico.parsing import GroundedAnswerParser, format_context, to_source_refs
from medico.prompts import NO_ANSWER

DOCS = [
    Document(page_content="ACE inhibitors are first-line.", metadata={"source": "htn.pdf", "page": 2, "score": 0.12}),
    Document(page_content="Metformin is first-line.", metadata={"source": "dm.pdf", "page": 1}),
]


def test_format_context_numbers_chunks_with_source_and_page():
    ctx = format_context(DOCS)
    assert ctx.startswith("[1] (htn.pdf, page 2)\nACE inhibitors")
    assert "[2] (dm.pdf, page 1)" in ctx


def test_to_source_refs_truncates_snippets():
    long_doc = Document(page_content="word " * 200, metadata={"source": "x.pdf", "page": 9})
    ref = to_source_refs([long_doc], snippet_chars=20)[0]
    assert ref.index == 1 and ref.page == 9
    assert len(ref.snippet) == 21 and ref.snippet.endswith("…")


def test_parser_keeps_valid_citations_in_order():
    parser = GroundedAnswerParser(sources=to_source_refs(DOCS))
    result = parser.parse("Use metformin [2]. ACE inhibitors are also first-line [1][2].")
    assert result.grounded is True
    assert [c.source for c in result.citations] == ["htn.pdf", "dm.pdf"]
    assert result.citations[0].score == 0.12


def test_parser_strips_citations_to_unknown_sources():
    parser = GroundedAnswerParser(sources=to_source_refs(DOCS))
    result = parser.parse("Beta blockers work [7].")
    assert result.answer == "Beta blockers work."
    assert result.citations == [] and result.grounded is False


def test_parser_flags_insufficient_context():
    parser = GroundedAnswerParser(sources=to_source_refs(DOCS))
    result = parser.parse(NO_ANSWER)
    assert result.insufficient_context is True and result.grounded is False
