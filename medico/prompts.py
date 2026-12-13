"""Prompt templates for question condensing and grounded answering."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

NO_ANSWER = "I could not find this in the provided documents."

CONDENSE_SYSTEM = (
    "Given the chat history and the latest user question, rewrite the question so it can be "
    "understood on its own, resolving pronouns and references such as 'it' or 'that drug'. "
    "Do NOT answer the question. If it is already standalone, return it unchanged. "
    "Return only the rewritten question."
)

condense_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", CONDENSE_SYSTEM),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)

ANSWER_SYSTEM = (
    "You are Medico AI, an assistant that answers questions about clinical documents.\n\n"
    "Rules:\n"
    "- Answer ONLY from the numbered context below. Do not use outside knowledge.\n"
    "- Cite every fact with the number of its source in square brackets, e.g. [1] or [2][3].\n"
    f'- If the context does not contain the answer, reply exactly: "{NO_ANSWER}"\n'
    "- Be concise and use plain language. Use bullet points for lists of symptoms, doses or steps.\n"
    "- You provide information, not medical advice. For decisions about a specific patient, "
    "recommend consulting a qualified clinician.\n\n"
    "Context:\n{context}"
)

answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", ANSWER_SYSTEM),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)
