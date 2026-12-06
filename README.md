# MediCare AI — Local-First Multimodal Healthcare Knowledge Assistant

MediCare AI is an educational, local-first healthcare knowledge assistant built with **FastAPI**, **LangGraph**, **Ollama**, **Sentence Transformers**, and **ChromaDB**. It combines semantic retrieval over an indexed medical encyclopedia, sequential local vision-language inference for uploaded or camera-captured images, browser-native voice input/output, and optional web-assisted retrieval.

> **Responsible AI & Clinical Disclaimer:** MediCare AI is intended strictly for **educational and informational purposes**. It does **not** provide medical diagnoses, prescriptions, or medication dosages, and it is **not** a substitute for a qualified healthcare professional. For urgent or severe symptoms, contact local emergency services immediately.

---

## Objectives

- Provide clear, accessible, bullet-pointed explanations for general health and medical education questions.
- Ground answers in locally indexed medical reference passages with transparent page citations (`[PDF p.N]`).
- Support multimodal interaction (text, image upload, webcam capture, voice-to-text, and text-to-speech) without paid APIs or cloud model dependencies.
- Run reliably on consumer hardware (8 GB RAM, CPU-only Windows) using memory-efficient sequential model loading.

---

## Key Features

- **Product Landing Page (`/`) & Integrated Chat Workspace (`/chat`):** Dedicated SaaS-style overview page with smooth-scroll navigation, live backend health indicator, and direct transition to the interactive assistant.
- **Medical Knowledge Retrieval (RAG):** Semantic search over a ChromaDB vector store (`data/chroma_db`, collection `medical_knowledge`) using `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- **Sequential Local Vision Understanding:** Validates uploaded/captured images (`JPEG`, `PNG`, `WebP`, max 5 MB), resizes them to at most `768 × 768` pixels via Pillow, unloads `llama3.2:1b`, runs `moondream` (`keep_alive=0`), unloads `moondream`, and reloads `llama3.2:1b` to synthesize visual observations with medical knowledge.
- **Voice Interaction (Browser-Native):**
  - **Voice-to-Text:** Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) streams spoken questions into the editable input box for review before sending.
  - **Text-to-Speech:** Web Speech Synthesis API (`window.speechSynthesis`) reads assistant answers aloud (excluding source citation metadata) with **Listen / Pause / Resume / Stop** controls.
- **Webcam Capture:** Browser `MediaDevices.getUserMedia` modal with live preview, capture, retake, and permission/device error handling.
- **Optional Web-Assisted Retrieval:** When `TAVILY_API_KEY` is configured in `.env`, LangGraph routes time-sensitive or low-similarity queries to Tavily search and cites returned URLs.

---

## Architecture & Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend API** | FastAPI + Uvicorn | Serves `/`, `/chat`, `/api/health`, `/api/chat`, and `/static` assets |
| **Agent Orchestration** | LangGraph (`StateGraph`) | 4-node workflow: `retrieve` → `route` → optional `web` → `answer` |
| **Local Text LLM** | Ollama (`llama3.2:1b`) | Generates educational responses (`num_ctx=3072`, `num_predict=512`) |
| **Local Vision Model** | Ollama (`moondream`) | Objective visual observation of resized images (`num_ctx=1536`, `keep_alive=0`) |
| **Embeddings & Vector DB** | `all-MiniLM-L6-v2` + ChromaDB | Local cosine-similarity search across indexed medical PDF chunks |
| **Workflow Checkpointing** | SQLite (`medical_memory.db`) | LangGraph `SqliteSaver` (`checkpoints` & `writes` tables keyed by `thread_id`) |
| **Optional Web Search** | Tavily (`tavily-python`) | Optional external web context when `TAVILY_API_KEY` is set |
| **Frontend** | Vanilla HTML, CSS, JavaScript | Responsive UI, MediaDevices webcam, Web Speech STT/TTS |

### LangGraph Workflow

1. **`retrieve` (`app/agent.py`):** Queries ChromaDB (`search_kb`, `top_k=3`, cosine similarity threshold `>= 0.30`). For follow-up questions referencing prior turns, enriches the search query with the previous user topic.
2. **`route` (`app/agent.py`):** Routes to `web` if current-guidance keywords appear or the top ChromaDB score is `< 0.62` (except follow-ups that already have PDF matches).
3. **`web` (`app/agent.py`):** Queries Tavily if `TAVILY_API_KEY` is configured; otherwise returns an empty list cleanly.
4. **`answer` (`app/agent.py`):** Combines condensed prior conversation context, objective visual observations (if any), retrieved PDF excerpts, and optional web results to answer the latest question.

---

## Project Structure

```text
├── app/
│   ├── __init__.py
│   ├── agent.py          # LangGraph StateGraph workflow, prompts, and SqliteSaver
│   ├── config.py         # Pydantic settings loaded from .env
│   ├── knowledge.py      # SentenceTransformer embeddings & ChromaDB search
│   └── main.py           # FastAPI routes, image preprocessing, sequential vision
├── static/
│   ├── app.js            # Chat logic, image upload, camera, STT, TTS
│   └── style.css         # Landing page & chat workspace styling
├── templates/
│   ├── landing.html      # Marketing homepage (GET /)
│   └── index.html        # Live chatbot workspace (GET /chat)
├── ingest.py             # PyMuPDF PDF chunking & ChromaDB ingestion script
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template (no real secrets)
└── LICENSE
```

---

## Installation & Setup

### 1. Prerequisites
- **Python 3.10+** (tested on Python 3.12 on Windows)
- **Ollama** installed and running locally ([https://ollama.com](https://ollama.com))
- At least **8 GB RAM** recommended for sequential `llama3.2:1b` + `moondream` CPU inference

### 2. Clone & Install Dependencies

```powershell
git clone https://github.com/aishakhan1814/Medical-Agenti-AI-Chatbot.git
cd Medical-Agenti-AI-Chatbot

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Pull Local Ollama Models

```powershell
# Required: Lightweight text generation model (~1.3 GB download, ~1.5 GB loaded RAM)
ollama pull llama3.2:1b

# Required for image upload / camera analysis (~1.74 GB download, loaded sequentially)
ollama pull moondream
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and adjust as needed (all core features work with `TAVILY_API_KEY` left blank):

```powershell
Copy-Item .env.example .env
```

### 5. Knowledge Base Ingestion (If Starting Fresh)

This project uses the **2002 Gale Encyclopedia of Medicine** as a historical reference PDF (not licensed for general redistribution). If `data/chroma_db` is not already populated, place your own legally obtained medical PDF at `data/Medical_book.pdf` and run:

```powershell
python ingest.py --pdf data/Medical_book.pdf
```

`ingest.py` extracts text page-by-page with PyMuPDF (`1100`-character chunks, `180`-character overlap), embeds them with `all-MiniLM-L6-v2`, and stores them in `data/chroma_db`.

---

## Running the Application

Start the FastAPI server (using `python -m uvicorn` avoids Windows Application Control issues with `.exe` shims):

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open in your browser:
- **Homepage:** `http://127.0.0.1:8000/`
- **Live Chatbot:** `http://127.0.0.1:8000/chat`
- **Health Endpoint:** `http://127.0.0.1:8000/api/health`

---

## Known Limitations

- **Conversation History Persistence:** `medical_memory.db` stores LangGraph workflow checkpoints (`checkpoints` and `writes` tables) keyed by `thread_id`. User-facing conversation history is held in browser memory during an active `/chat` session; refreshing the page starts a new `conversation_id`, and there is currently no UI or API endpoint to list or reload past threads.
- **CPU Inference Latency:** On an 8 GB RAM CPU-only machine, text responses typically take ~35–85 seconds and sequential image + text requests take ~2.5 minutes due to model swapping and OS memory paging.
- **Browser API Dependencies:** Web Speech API (`SpeechRecognition`) is supported in Chromium-based browsers (Chrome/Edge) and may require internet connectivity; webcam capture requires browser camera permissions.
- **Historical Knowledge Source:** The 2002 Gale Encyclopedia of Medicine is historical; medical guidelines evolve over time.
- **Local Development Auth:** `auth()` in `app/main.py` is disabled for local development. Do **not** expose this unauthenticated server publicly.

---

## Future Enhancements

- Add relational `conversations` and `messages` tables in SQLite with `GET /api/conversations` endpoints and a sidebar thread switcher for full persistent chat history.
- Render structured Markdown formatting (headings, bold text, clickable links) in assistant chat bubbles.
- Add token authentication (`API_TOKEN`) enforcement and rate limiting before any multi-user deployment.
- Support streaming responses (`/api/chat/stream`) to reduce perceived latency on CPU inference.
