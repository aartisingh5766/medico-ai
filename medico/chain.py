"""Conversational RAG: condense follow-ups, retrieve top-k chunks, stream a cited answer."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from medico.config import settings
from medico.parsing import GroundedAnswerParser, format_context, to_source_refs
from medico.prompts import answer_prompt, condense_prompt
from medico.schemas import GroundedAnswer

MAX_HISTORY_MESSAGES = 10  # last 5 question/answer turns


def load_vectorstore(path: Optional[Path] = None, embeddings: Optional[Embeddings] = None) -> FAISS:
    path = path or settings.vectorstore_dir
    if not (path / "index.faiss").exists():
        raise FileNotFoundError(f"No FAISS index in {path}. Run `python -m medico.ingest` first.")
    if embeddings is None:
        from medico.embeddings import get_embeddings

        embeddings = get_embeddings()
    # The index is built locally by medico.ingest, so loading its docstore pickle is trusted.
    return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)


def get_llm() -> BaseChatModel:
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    endpoint = HuggingFaceEndpoint(
        repo_id=settings.llm_repo_id,
        task="text-generation",
        temperature=settings.llm_temperature,
        max_new_tokens=settings.llm_max_new_tokens,
        streaming=True,
    )
    return ChatHuggingFace(llm=endpoint)


@dataclass
class MedicoChat:
    """One chat session: its own memory, plus the shared vector store and LLM."""

    vectorstore: FAISS
    llm: BaseChatModel
    top_k: int = settings.top_k
    history: InMemoryChatMessageHistory = field(default_factory=InMemoryChatMessageHistory)
    last_answer: Optional[GroundedAnswer] = None
    last_query: Optional[str] = None

    def _recent_history(self):
        return self.history.messages[-MAX_HISTORY_MESSAGES:]

    async def condense(self, question: str) -> str:
        """Turn a follow-up like 'what about its side effects?' into a standalone search query."""
        if not self.history.messages:
            return question
        chain = condense_prompt | self.llm | StrOutputParser()
        rewritten = await chain.ainvoke({"question": question, "chat_history": self._recent_history()})
        return rewritten.strip() or question

    def retrieve(self, query: str) -> list[Document]:
        hits = self.vectorstore.similarity_search_with_score(query, k=self.top_k)
        docs = []
        for doc, score in hits:
            doc.metadata["score"] = round(float(score), 4)
            docs.append(doc)
        return docs

    async def astream(self, question: str) -> AsyncIterator[str]:
        """Stream answer tokens; afterwards `last_answer` holds the parsed, cited result."""
        self.last_query = await self.condense(question)
        docs = self.retrieve(self.last_query)
        sources = to_source_refs(docs)

        chain = answer_prompt | self.llm | StrOutputParser()
        parts: list[str] = []
        async for token in chain.astream(
            {"question": question, "context": format_context(docs), "chat_history": self._recent_history()}
        ):
            parts.append(token)
            yield token

        self.last_answer = GroundedAnswerParser(sources=sources).parse("".join(parts))
        self.history.add_user_message(question)
        self.history.add_ai_message(self.last_answer.answer)

    async def ask(self, question: str) -> GroundedAnswer:
        async for _ in self.astream(question):
            pass
        assert self.last_answer is not None
        return self.last_answer
