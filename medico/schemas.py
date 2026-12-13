"""Structured output returned for every chatbot answer."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    """A retrieved chunk that the answer can cite as [n]."""

    index: int = Field(description="1-based citation number shown to the model and the user")
    source: str = Field(description="PDF file name")
    page: int = Field(description="1-based page number")
    snippet: str = Field(description="Short excerpt of the chunk")
    score: Optional[float] = Field(default=None, description="FAISS distance (lower is closer)")


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[SourceRef] = Field(default_factory=list, description="Sources the answer cited")
    grounded: bool = Field(description="True when the answer cites at least one retrieved source")
    insufficient_context: bool = Field(
        default=False, description="True when the model said the documents do not contain the answer"
    )
