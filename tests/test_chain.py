import asyncio
from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.vectorstores import InMemoryVectorStore

from medico.chain import MedicoChat
from medico.ingest import load_pdfs, split_documents


def _chat(pdf_dir: Path, tmp_path: Path, embeddings, replies: list[str]) -> MedicoChat:
    # Same interface as FAISS (similarity_search_with_score), with no native library needed.
    store = InMemoryVectorStore.from_documents(split_documents(load_pdfs(pdf_dir)), embeddings)
    llm = GenericFakeChatModel(messages=iter(AIMessage(content=r) for r in replies))
    return MedicoChat(vectorstore=store, llm=llm, top_k=2)


def test_streams_tokens_and_parses_cited_answer(pdf_dir, tmp_path, embeddings):
    chat = _chat(pdf_dir, tmp_path, embeddings, ["Lisinopril is a first-line ACE inhibitor [1]."])

    async def collect():
        return [t async for t in chat.astream("What is first-line for hypertension?")]

    tokens = asyncio.run(collect())
    assert len(tokens) > 1  # streamed, not one block
    result = chat.last_answer
    assert result.grounded and len(result.citations) == 1
    assert result.citations[0].source.endswith(".pdf")


def test_follow_up_is_condensed_using_memory(pdf_dir, tmp_path, embeddings):
    chat = _chat(
        pdf_dir,
        tmp_path,
        embeddings,
        [
            "Metformin is first-line [1].",  # answer to turn 1
            "What are the side effects of metformin?",  # condensed turn-2 question
            "I could not find this in the provided documents.",  # answer to turn 2
        ],
    )
    asyncio.run(chat.ask("What is first-line for type 2 diabetes?"))
    second = asyncio.run(chat.ask("What about its side effects?"))

    assert chat.last_query == "What are the side effects of metformin?"
    assert second.insufficient_context is True
    assert len(chat.history.messages) == 4
