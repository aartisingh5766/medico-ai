<h1 align="center">🩺 Medico AI: Clinical RAG Chatbot</h1>

<p align="center">
  A retrieval-augmented chatbot that answers questions about <b>clinical PDFs</b> and cites the exact
  file and page behind every answer. Built with <b>LangChain</b>, <b>HuggingFace</b> embeddings, a
  <b>FAISS</b> vector store and a streaming <b>Chainlit</b> chat UI.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain&logoColor=white">
  <img alt="HuggingFace" src="https://img.shields.io/badge/HuggingFace-Embeddings%20%26%20LLM-FFD21E?logo=huggingface&logoColor=black">
  <img alt="FAISS" src="https://img.shields.io/badge/Vector%20store-FAISS-0467DF">
  <img alt="Chainlit" src="https://img.shields.io/badge/UI-Chainlit-F80061">
</p>

---

## 📑 Table of contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Tech stack](#-tech-stack)
- [Getting started](#-getting-started)
- [Configuration](#-configuration)
- [How it works](#-how-it-works)
- [Project structure](#-project-structure)
- [Testing](#-testing)
- [Disclaimer](#-disclaimer)

## ✨ Features

- **End-to-end RAG pipeline**: ingests clinical PDFs, cleans the text, splits it into overlapping chunks and
  indexes HuggingFace sentence embeddings in a FAISS vector store.
- **Grounded answers with source references**: top-k semantic retrieval; the model must cite every fact as
  `[n]`, and each citation maps back to a PDF file, page and snippet.
- **Hallucination guard**: an output parser drops citations to sources that were never retrieved, flags answers
  with no valid citation as ungrounded, and detects "not in the documents" replies.
- **Multi-turn conversations**: conversational memory plus a question-condensing step, so follow-ups like
  *"what about its side effects?"* are rewritten into standalone search queries before retrieval.
- **Structured output**: every answer is parsed into a typed `GroundedAnswer` (Pydantic) with citations, a
  `grounded` flag and an `insufficient_context` flag.
- **Real-time streaming UI**: Chainlit streams tokens as they are generated and shows each cited source in a
  side panel.

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["Ingestion (python -m medico.ingest)"]
        A[Clinical PDFs] --> B[PyPDFLoader + text cleaning]
        B --> C[RecursiveCharacterTextSplitter<br/>overlapping chunks]
        C --> D[HuggingFace embeddings]
        D --> E[(FAISS index)]
    end

    subgraph Chat ["Chat (chainlit run app.py)"]
        U[User question] --> Q[Condense with chat history]
        Q --> R[Top-k similarity search]
        E --> R
        R --> P[Prompt with numbered context]
        P --> L[LLM - HuggingFace Inference API]
        L -->|token stream| UI[Chainlit UI]
        L --> O[GroundedAnswerParser]
        O -->|citations + flags| UI
        O --> M[(Conversation memory)]
        M --> Q
    end
```

## 🧰 Tech stack

| Layer | Technology |
|---|---|
| Orchestration | LangChain (LCEL, prompt templates, chat history) |
| PDF loading | `pypdf` via `PyPDFLoader` |
| Chunking | `RecursiveCharacterTextSplitter` (1000 chars, 150 overlap) |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (local, CPU) |
| Vector store | FAISS |
| LLM | `mistralai/Mistral-7B-Instruct-v0.3` via HuggingFace Inference API (configurable) |
| Output parsing | Custom LangChain `BaseOutputParser` → Pydantic `GroundedAnswer` |
| UI | Chainlit (token streaming, source side panel) |
| Tests / CI | pytest with fake LLM and embeddings, GitHub Actions |

## 🚀 Getting started

**Prerequisites:** Python 3.10+, and a free [Hugging Face access token](https://huggingface.co/settings/tokens).

```bash
git clone https://github.com/aartisingh5766/medico-ai.git
cd medico-ai

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then put your token in HUGGINGFACEHUB_API_TOKEN
```

1. **Add documents:** copy clinical PDFs (for example public treatment guidelines or drug monographs) into
   `data/pdfs/`.
2. **Build the index:**

   ```bash
   python -m medico.ingest
   ```

3. **Start the chatbot:**

   ```bash
   chainlit run app.py -w
   ```

   Open http://localhost:8000 and ask a question such as *"What is the first-line treatment for hypertension?"*,
   then a follow-up such as *"What are its common side effects?"*.

## ⚙️ Configuration

All settings are environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `HUGGINGFACEHUB_API_TOKEN` | (none) | Token for the hosted LLM |
| `LLM_REPO_ID` | `mistralai/Mistral-7B-Instruct-v0.3` | Chat model on the HF Inference API |
| `LLM_TEMPERATURE` | `0.1` | Low temperature for factual answers |
| `LLM_MAX_NEW_TOKENS` | `512` | Answer length limit |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `PDF_DIR` | `data/pdfs` | Folder of PDFs to ingest |
| `VECTORSTORE_DIR` | `vectorstore` | Where the FAISS index is saved |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking parameters |
| `TOP_K` | `4` | Number of chunks retrieved per question |

## 🔍 How it works

1. **Ingest** ([`medico/ingest.py`](medico/ingest.py)): each PDF page is loaded, cleaned (hyphenated line
   breaks re-joined, whitespace normalised) and tagged with its file name and page number. Pages are split into
   overlapping chunks so facts that straddle a boundary are not lost, embedded, and saved as a FAISS index.
2. **Condense** ([`medico/chain.py`](medico/chain.py)): if there is chat history, the LLM rewrites the latest
   question into a standalone query, which makes retrieval work for follow-ups.
3. **Retrieve**: the top-k most similar chunks are numbered `[1]…[k]` and inserted into the prompt
   ([`medico/prompts.py`](medico/prompts.py)), which tells the model to answer only from that context, cite
   every fact and say so when the answer is not there.
4. **Stream and parse**: tokens stream to the UI as they are generated. The full answer is then parsed by
   `GroundedAnswerParser` ([`medico/parsing.py`](medico/parsing.py)) into a `GroundedAnswer`
   ([`medico/schemas.py`](medico/schemas.py)):

   ```json
   {
     "answer": "First-line options include ACE inhibitors such as lisinopril [1] ...",
     "citations": [{"index": 1, "source": "hypertension.pdf", "page": 2, "snippet": "First-line treatment ...", "score": 0.41}],
     "grounded": true,
     "insufficient_context": false
   }
   ```

5. **Remember**: the question and the cleaned answer are stored in the session's chat history (last 5 turns are
   sent to the model).

## 📁 Project structure

```
medico-ai/
├── app.py                  # Chainlit UI: streaming + source side panel
├── chainlit.md             # Chainlit welcome screen
├── medico/
│   ├── config.py           # Settings from environment variables
│   ├── embeddings.py       # HuggingFace embedding factory
│   ├── ingest.py           # PDF -> chunks -> FAISS pipeline (CLI)
│   ├── prompts.py          # Condense and answer prompt templates
│   ├── parsing.py          # Context formatting + GroundedAnswerParser
│   ├── schemas.py          # Pydantic output models
│   └── chain.py            # MedicoChat: memory, retrieval, streaming
├── tests/                  # pytest suite (fake LLM + fake embeddings)
├── data/pdfs/              # Put your PDFs here (not committed)
├── requirements.txt
└── requirements-dev.txt
```

## 🧪 Testing

The tests generate small PDFs on the fly and use LangChain's fake chat model and fake embeddings, so they need
no API token and no model download:

```bash
pip install -r requirements-dev.txt
pytest -q
```

They cover text cleaning, page metadata, chunk overlap, FAISS save/load, citation parsing, token streaming and
follow-up question condensing with memory.

## ⚠️ Disclaimer

Medico AI is a portfolio project. It returns information from the documents you give it and is **not** a
substitute for professional medical advice, diagnosis or treatment.
