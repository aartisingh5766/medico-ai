"""Parse the model's free-text answer into a structured, citation-checked GroundedAnswer."""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_core.output_parsers import BaseOutputParser

from medico.prompts import NO_ANSWER
from medico.schemas import GroundedAnswer, SourceRef

_CITATION = re.compile(r"\[(\d+)\]")


def format_context(docs: list[Document]) -> str:
    """Number retrieved chunks so the model can cite them as [1], [2], ..."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[{i}] ({src}, page {page})\n{doc.page_content}")
    return "\n\n".join(blocks)


def to_source_refs(docs: list[Document], snippet_chars: int = 240) -> list[SourceRef]:
    refs = []
    for i, doc in enumerate(docs, start=1):
        text = " ".join(doc.page_content.split())
        refs.append(
            SourceRef(
                index=i,
                source=str(doc.metadata.get("source", "unknown")),
                page=int(doc.metadata.get("page", 0) or 0),
                snippet=text[:snippet_chars] + ("…" if len(text) > snippet_chars else ""),
                score=doc.metadata.get("score"),
            )
        )
    return refs


class GroundedAnswerParser(BaseOutputParser[GroundedAnswer]):
    """Keeps only citations that point at retrieved sources and flags ungrounded answers."""

    sources: list[SourceRef]

    def parse(self, text: str) -> GroundedAnswer:
        valid = {s.index: s for s in self.sources}
        cited: list[int] = []
        for match in _CITATION.finditer(text):
            n = int(match.group(1))
            if n in valid and n not in cited:
                cited.append(n)

        # Drop citation markers that point to sources that were never retrieved.
        answer = _CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", text)
        answer = re.sub(r"[ \t]{2,}", " ", answer)
        answer = re.sub(r"[ \t]+([.,;:])", r"\1", answer).strip()

        insufficient = NO_ANSWER.lower().rstrip(".") in answer.lower()
        return GroundedAnswer(
            answer=answer,
            citations=[valid[n] for n in sorted(cited)],
            grounded=bool(cited) and not insufficient,
            insufficient_context=insufficient,
        )

    @property
    def _type(self) -> str:
        return "grounded_answer"
