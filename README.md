# MediCare AI — Local-First Healthcare Knowledge Assistant

MediCare AI is a local-first, multimodal medical education chatbot built with **FastAPI**, **LangGraph**, **Ollama**, **ChromaDB**, and **Sentence Transformers**. It retrieves relevant passages from an indexed medical encyclopedia, optionally supplements them with web search, interprets uploaded or camera-captured images locally, and supports browser-native voice input and text-to-speech.

> **Responsible AI Disclaimer:** MediCare AI is intended strictly for **educational and informational purposes**. It is **not** a medical device, does **not** provide confirmed diagnoses, prescriptions, or medication dosages, and does **not** replace a qualified healthcare professional. In an emergency, contact local emergency services immediately.

---

## Table of Contents
- [Project Overview & Objectives](#project-overview--objectives)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [System Architecture & Workflows](#system-architecture--workflows)
- [Windows Installation & Setup](#windows-installation--setup)
- [Ollama Model Setup](#ollama-model-setup)
- [Knowledge Base Setup & Ingestion](#knowledge-base-setup--ingestion)
- [Running the Application](#running-the-application)
- [API Overview](#api-overview)
- [Known Limitations](#known-limitations)
- [Future Enhancements](#future-enhancements)

---

## Project Overview & Objectives

Accessing understandable health information without sending sensitive questions or images to external commercial APIs is a key challenge in privacy-conscious AI applications. MediCare AI demonstrates a complete, zero-cost, locally running RAG (Retrieval-Augmented Generation) and multimodal assistant designed to run on consumer hardware (tested on an 8 GB RAM Windows PC):

1. **Grounded Medical Education:** Answer general health, symptom, cause, and prevention questions in plain language with page-level citations (`[PDF p.N]`).
2. **Privacy-First Local Inference:** Run embeddings (`all-MiniLM-L6-v2`), vector search (`ChromaDB`), text generation (`llama3.2:1b`), and image description (`moondream`) locally without paid APIs.
3. **Sequential Memory Management:** Fit both text and vision inference on an 8 GB RAM system by unloading one Ollama model before loading the other.
4. **Accessible Multimodal UI:** Provide a clean healthcare SaaS landing page (`/`) and an integrated chat workspace (`/chat`) with image upload, webcam capture, editable voice-to-text, and text-to-speech controls.

---

## Features

- **Landing Page & Integrated Workspace:**
  - `GET /` serves the product overview homepage ([templates/landing.html](templates/landing.html)).
  - `GET /chat` serves the interactive medical assistant ([templates/index.html](templates/index.html)).
- **RAG Medical Knowledge Retrieval:** Searches a local ChromaDB collection (`medical_knowledge`, cosine similarity, threshold `>= 0.30`) indexed from a medical encyclopedia PDF.
- **Local Medical Image Understanding:**
  - Upload JPEG, PNG, or WebP images (up to 5 MB) or capture a photo via browser webcam (`navigator.mediaDevices.getUserMedia`).
  - Resizes images to a maximum of `768 × 768` pixels using Pillow (`preprocess_image`) and inspects them sequentially using local Ollama `moondream`.
  - Presents visual observations as objective descriptions only, never as a diagnosis.
- **Voice Interaction (Browser-Native):**
  - **Voice-to-Text:** Uses the Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) to transcribe speech into the editable message box before sending.
  - **Text-to-Speech:** Uses `window.speechSynthesis` on every assistant message with **Listen**, **Pause/Resume**, and **Stop** controls, reading only the response body (excluding source metadata).
- **Optional Web-Assisted Retrieval:** If `TAVILY_API_KEY` is configured in `.env`, LangGraph routes time-sensitive or low-similarity queries to Tavily search and cites returned URLs.
- **LangGraph Workflow & SQLite Checkpointing:** Uses `SqliteSaver` (`medical_memory.db`) for per-thread LangGraph execution checkpointing (`X-Conversation-ID` → `thread_id`).

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic Settings, HTTPX |
| **Agent Orchestration** | LangGraph (`StateGraph`), `langgraph-checkpoint-sqlite` (`SqliteSaver`) |
| **Local LLM (Text)** | Ollama — `llama3.2:1b` (1.3 GB disk, ~1.5 GB RAM, `num_ctx=3072`) |
| **Local VLM (Vision)** | Ollama — `moondream` (Moondream 2, ~1.74 GB disk, `num_ctx=1536`) |
| **Embeddings & Vector DB** | `sentence-transformers/all-MiniLM-L6-v2`, ChromaDB (`data/chroma_db`) |
| **Image Preprocessing** | Pillow (`PIL`) |
| **PDF Ingestion** | PyMuPDF (`pymupdf`) |
| **Optional Web Search** | Tavily (`tavily-python`) |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (ES6+), Web Speech API, MediaDevices API |

---

## System Architecture & Workflows

### 1. RAG & LangGraph Workflow (`app/agent.py`, `app/knowledge.py`)
1. **Retrieve (`retrieve` node):** Embeds the user's latest question (enriched with the prior user topic for short follow-ups, plus any visual observation) using `all-MiniLM-L6-v2` and queries ChromaDB (`top_k=3`, cosine score `>= 0.30`).
2. **Route (`route` node):** Sends the state to `web_search` if current/guideline keywords appear or if the top ChromaDB match score is `< 0.62` (skipped for follow-ups that already have PDF context); otherwise routes directly to `answer`.
3. **Web Search (`web_search` node):** Calls Tavily if `TAVILY_API_KEY` is set; otherwise returns `[]`.
4. **Answer (`answer` node):** Combines a compact conversation-context block, visual observations, historical PDF excerpts, and optional web results, placing the current question at the end of the prompt to prevent small-model repetition, and invokes `llama3.2:1b`.

### 2. Sequential Medical Image Understanding (`app/main.py`)
To avoid loading `llama3.2:1b` (~1.5 GB) and `moondream` (~1.74 GB) simultaneously on an 8 GB RAM CPU-only machine:
1. Validate image MIME type (`image/jpeg`, `image/png`, `image/webp`) and size (`<= 5 MB`).
2. Resize to at most `768 × 768` pixels and re-encode as JPEG (`preprocess_image`).
3. Unload any resident Ollama models (`unload_resident_models`).
4. Load `moondream` with `keep_alive: 0` to generate objective visual observations.
5. Guarantee `moondream` is unloaded (`unload_ollama_model`) in a `finally` block.
6. Run `graph.invoke(...)` with `llama3.2:1b` combining the visual observation, question, and ChromaDB context.

### 3. LangGraph & SQLite Checkpointing
`app/agent.py` compiles the graph with `SqliteSaver` connected to `medical_memory.db`. Each `/chat` session sends a UUID in the `X-Conversation-ID` header, which maps to LangGraph's `thread_id`.
- **Important note:** `medical_memory.db` stores LangGraph execution checkpoints (`checkpoints` and `writes` BLOB tables) for workflow state isolation. **Persistent user-facing conversation history (listing, naming, and reloading past chats across browser reloads) is not implemented.** Refreshing `/chat` starts a new `conversation_id`.

---

## Windows Installation & Setup

### Prerequisites
- Windows 10/11 (64-bit)
- Python 3.12+
- [Ollama for Windows](https://ollama.com/download)

### 1. Clone and create a virtual environment
```powershell
git clone https://github.com/aishakhan1814/Medical-Agenti-AI-Chatbot.git
cd Medical-Agenti-AI-Chatbot

python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Python dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and adjust values if needed (no paid API keys are required):
```powershell
Copy-Item .env.example .env
```

---

## Ollama Model Setup

Pull the two local models used by MediCare AI:

```powershell
# Text generation model (~1.3 GB download)
ollama pull llama3.2:1b

# Vision model (~1.74 GB download)
ollama pull moondream
```

Verify installed models:
```powershell
ollama list
```

---

## Knowledge Base Setup & Ingestion

The knowledge base indexes a 2002 *Gale Encyclopedia of Medicine* PDF into ChromaDB (`data/chroma_db`, collection `medical_knowledge`, ~3,715 chunks at 1,100 chars with 180-char overlap).

> **Copyright & Licensing Notice:** Do **not** redistribute copyrighted medical reference PDFs in public forks unless you hold redistribution rights. Place your legally obtained reference PDF at `data/Medical_book.pdf` locally and run the ingestion script:

```powershell
python ingest.py --pdf data/Medical_book.pdf
```

If `data/chroma_db` is already populated on your machine, you do **not** need to re-run `ingest.py`.

---

## Running the Application

Start the local FastAPI server (bound to `127.0.0.1` only):
```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
*(Using `python -m uvicorn` is recommended on Windows systems where Application Control policies block `uvicorn.exe` shims. If port `8000` is occupied, use `--port 8001`.)*

Open in your browser:
- **Marketing Homepage:** `http://127.0.0.1:8000/`
- **Live Medical Chat:** `http://127.0.0.1:8000/chat`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`

---

## API Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the MediCare AI product landing page (`templates/landing.html`). |
| `GET` | `/chat` | Serves the interactive medical chatbot workspace (`templates/index.html`). |
| `GET` | `/api/health` | Returns ChromaDB chunk count, configured Ollama text/vision models, `vision_available`, and `web_search` status. |
| `POST` | `/api/chat` | Accepts `{ "message": str, "history": [...], "image_data": str | null }` with optional `X-Conversation-ID` header; returns `{ "answer", "sources", "tools", "vision_used", "vision_warning", "conversation_id" }`. |

---

## Known Limitations

- **No Persistent User-Facing Chat History:** `medical_memory.db` stores LangGraph checkpoints only; there is no sidebar list or endpoint to reload previous conversations after a browser refresh.
- **CPU Inference Latency on 8 GB RAM:** Sequential `moondream` + `llama3.2:1b` execution on CPU-only hardware relies on system paging when free RAM is low and can take ~40–160 seconds per request.
- **Historical Knowledge Source:** The indexed 2002 *Gale Encyclopedia of Medicine* is a historical reference; responses identify it as historical and may be outdated for newer clinical guidelines unless Tavily web search is enabled.
- **Browser-Dependent Speech APIs:** Voice-to-text (`SpeechRecognition`) is supported in Chromium-based browsers (Chrome, Edge) and is not supported in all browsers (e.g., Firefox).
- **Local Development Auth:** `auth()` in `app/main.py` is intentionally disabled for local loopback development; **do not expose this unauthenticated server publicly** without implementing token verification.
- **Plain-Text Message Rendering:** Assistant replies are rendered via `textContent` to prevent XSS, so Markdown markers (`**`) appear literally.

---

## Future Enhancements

- Add relational `conversations` and `messages` tables in SQLite with `GET /api/conversations` and `GET /api/conversations/{id}` endpoints for persistent chat history in the sidebar.
- Enforce Bearer token authentication (`API_TOKEN`) and strict CORS origins before any networked deployment.
- Add safe Markdown rendering (e.g., sanitized HTML lists/headings) in the chat message bubbles.
- Support streaming responses (`/api/chat/stream`) to reduce perceived latency on CPU-only hardware.
