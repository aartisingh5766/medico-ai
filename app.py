"""Chainlit chat UI with real-time token streaming and clickable source references.

Run:  chainlit run app.py -w
"""

from __future__ import annotations

import chainlit as cl

from medico.chain import MedicoChat, get_llm, load_vectorstore

_store = None
_llm = None


def _shared():
    """Load the FAISS index and the LLM once per process, not once per chat."""
    global _store, _llm
    if _store is None:
        _store = load_vectorstore()
        _llm = get_llm()
    return _store, _llm


@cl.on_chat_start
async def start() -> None:
    try:
        store, llm = _shared()
    except FileNotFoundError as exc:
        await cl.Message(content=f"⚠️ {exc}").send()
        return
    cl.user_session.set("chat", MedicoChat(vectorstore=store, llm=llm))
    await cl.Message(
        content=(
            "👋 Hi, I'm **Medico AI**. Ask me anything about the clinical documents in my library. "
            "Every answer cites the page it came from.\n\n"
            "_For information only, not medical advice._"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    chat = cl.user_session.get("chat")
    if chat is None:
        await cl.Message(content="The knowledge base is not loaded. Run `python -m medico.ingest` and restart.").send()
        return

    reply = cl.Message(content="")
    async for token in chat.astream(message.content):
        await reply.stream_token(token)

    result = chat.last_answer
    if result is None:
        return
    reply.content = result.answer
    if result.citations:
        reply.elements = [
            cl.Text(
                name=f"[{c.index}] {c.source} p.{c.page}",
                content=f"**{c.source}, page {c.page}**\n\n{c.snippet}",
                display="side",
            )
            for c in result.citations
        ]
        reply.content += "\n\n**Sources:** " + ", ".join(
            f"[{c.index}] {c.source} p.{c.page}" for c in result.citations
        )
    await reply.update()
