# CampusMind

**A local-first, privacy-preserving Retrieval-Augmented Generation (RAG) assistant for campus academic and student ERP queries.**

CampusMind replaces manual searching through scattered college circulars, PDFs, Word documents, and photographed notice boards with a conversational AI interface. Every component—embeddings, vector search, OCR, and the language model—runs locally on open-source software, so no institutional documents or student queries ever leave the campus machine.

---

## Features

- **Dual-Portal Interface:**
  - **Student Mode:** Open-access chat interface where students ask questions in plain English and receive factual answers grounded in official campus documents, followed by suggested next-step questions.
  - **Admin Mode:** Password-protected management console for non-technical staff to upload, title, rename, and delete documents without writing code.
- **Unified Multi-Format Ingestion:** Supports **PDF, DOCX, TXT**, and **images** (PNG, JPG, JPEG, WEBP) with built-in **EasyOCR** (English, CPU) for scanned notices and notice-board photos.
- **LIFO Document Stack:** Uploaded documents are managed in a Last-In-First-Out stack (newest first) with metadata persisted in JSON (`uploaded_docs_metadata.json`).
- **Synchronized Vector Index:** Deleting a document removes its file and metadata and automatically rebuilds the ChromaDB collection so outdated circulars do not influence future answers.
- **Multi-Turn Conversation Support:** Uses conversational query rewriting to turn follow-up questions (e.g., *"what documents are required?"*) into standalone queries before retrieval.
- **100% Local & Zero API Cost:** Powered by **Ollama (`llama3.2`)** and **`all-MiniLM-L6-v2`** embeddings with persistent **ChromaDB** storage.

---

## Architecture

CampusMind uses a three-layer architecture:

1. **Presentation Layer (`app.py`):** Streamlit web application with portal selection, Student chat view, and password-protected Admin console.
2. **Application Layer (`rag_backend.py`):** Handles text extraction (`pypdf`, `python-docx`, `EasyOCR`), chunking (`1000` chars, `200` overlap), embedding generation, and the LangChain conversational RAG pipeline.
3. **Data & Model Layer:**
   - Local document store (`data/` folder + `uploaded_docs_metadata.json`)
   - Persistent vector store (`chroma_db/` collection: `campus_docs`)
   - Local LLM served via Ollama (`llama3.2`, `temperature=0.2`)

### Workflows
- **Ingestion Flow (Admin):** Upload File → Extract Text / OCR → Split into Chunks → Embed with `all-MiniLM-L6-v2` → Store in ChromaDB.
- **Query Flow (Student):** Student Question → Rephrase with Chat History → Retrieve Top-7 Chunks from ChromaDB → Build Prompt (Context + History + Question) → Generate Answer + Related Next Steps via Llama 3.2.

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Frontend / UI** | Streamlit |
| **Orchestration** | LangChain (`langchain`, `langchain-community`, `langchain-chroma`, `langchain-ollama`) |
| **LLM (Local)** | Llama 3.2 via Ollama |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) |
| **Vector Database** | ChromaDB (persistent local storage) |
| **OCR** | EasyOCR (`gpu=False`), Pillow, NumPy |
| **Document Parsing** | `pypdf`, `python-docx` |

---

## System Requirements

- **OS:** Windows, Linux, or macOS
- **Python:** 3.10 or later
- **RAM:** 8 GB minimum (16 GB recommended)
- **Storage:** ~10 GB free for Python packages, Ollama model, embeddings, OCR models, and ChromaDB
- **GPU:** Optional (runs comfortably on CPU / Apple Silicon)


