
import base64
import io
from pathlib import Path
from uuid import uuid4
import secrets

import httpx
from PIL import Image
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.agent import graph
from app.knowledge import get_collection
from app.conversations import (
    append_exchange,
    create_conversation,
    delete_conversation,
    get_conversation,
    get_recent_history,
    list_conversations,
    update_conversation_title,
    validate_conversation_id,
)


ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Medical Agent Educational API",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins.split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Conversation-ID"],
)

# Mount static files only if the directory exists
STATIC_DIR = ROOT / "static"

if STATIC_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=STATIC_DIR),
        name="static"
    )


ALLOWED_IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp")
MAX_IMAGE_BYTES = 5_000_000
MAX_IMAGE_DIM = 768


def unload_ollama_model(model_name: str) -> None:
    """Ask Ollama to immediately unload a model from memory (keep_alive=0)."""
    try:
        httpx.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/generate",
            json={"model": model_name, "keep_alive": 0},
            timeout=10.0,
        )
    except Exception:
        pass


def unload_resident_models(exclude: str | None = None) -> None:
    """Unload any currently resident Ollama models (except optional exclude) to free RAM."""
    try:
        resp = httpx.get(
            f"{settings.ollama_base_url.rstrip('/')}/api/ps",
            timeout=5.0,
        )
        if resp.status_code != 200:
            return
        for item in resp.json().get("models", []):
            name = item.get("name", "")
            if name and name != exclude:
                unload_ollama_model(name)
    except Exception:
        pass


def preprocess_image(raw: bytes) -> str:
    """Validate and resize an image to at most 768x768 pixels, returning base64 JPEG."""
    with Image.open(io.BytesIO(raw)) as img:
        img = img.convert("RGB")
        img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


class ChatRequest(BaseModel):
    message: str = Field(default="", max_length=4000)
    history: list[dict[str, str]] = Field(
        default_factory=list,
        max_length=10
    )
    image_data: str | None = None
    conversation_id: str | None = None


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Chat", max_length=80)


class ConversationUpdateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


def check_ollama_vision_available() -> bool:
    """Check whether the configured local Ollama vision model is installed."""
    try:
        resp = httpx.get(
            f"{settings.ollama_base_url.rstrip('/')}/api/tags",
            timeout=3.0
        )
        if resp.status_code != 200:
            return False
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        target = settings.ollama_vision_model
        return any(m == target or m.startswith(f"{target}:") for m in models)
    except Exception:
        return False


def inspect_image(data: str | None) -> tuple[str, str | None]:
    """Validate, resize (<=768x768), and describe visible features via sequential local Ollama vision."""
    if not data:
        return "", None

    try:
        header, payload = data.split(",", 1)
        mime = header.split(";")[0].split(":")[1].lower()
        raw = base64.b64decode(payload, validate=True)
        if mime not in ALLOWED_IMAGE_TYPES:
            raise ValueError("Only JPEG, PNG, and WebP images are supported.")
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Image size must be 5 MB or less.")
        resized_b64 = preprocess_image(raw)
    except (ValueError, IndexError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

    if not check_ollama_vision_available():
        warning = (
            f"Local vision model '{settings.ollama_vision_model}' is not installed yet. "
            f"Run 'ollama pull {settings.ollama_vision_model}' (~1.7 GB) when sufficient RAM is available."
        )
        return "", warning

    prompt = (
        "Describe only objectively visible features in this image that may be relevant to health education. "
        "Do not diagnose, estimate severity, or claim that a normal appearance rules out illness. "
        "If the image is unclear, state that clearly."
    )

    # Step 1: Unload text LLM (and any other resident model) before loading vision model
    unload_resident_models(exclude=settings.ollama_vision_model)

    try:
        resp = httpx.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": settings.ollama_vision_model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [resized_b64],
                    }
                ],
                "stream": False,
                "keep_alive": 0,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 200,
                    "num_ctx": 1536,
                },
            },
            timeout=120.0,
        )
        if resp.status_code != 200:
            return "", f"Local vision model returned status {resp.status_code}."
        content = (resp.json().get("message", {}).get("content") or "").strip()
        if not content:
            return "", "Local vision model returned an empty observation."
        return content, None
    except Exception as exc:
        print("Vision error:", repr(exc), flush=True)
        return "", f"Local vision analysis failed ({type(exc).__name__}); please try again."
    finally:
        # Step 2: Guarantee vision model is unloaded before loading Llama 3.2 1B
        unload_ollama_model(settings.ollama_vision_model)


def auth(authorization: str | None):
    # Authentication disabled for local development.
    # Do not expose this unauthenticated server publicly.
    return


@app.get("/", response_class=HTMLResponse)
def home():
    landing_file = ROOT / "templates" / "landing.html"
    if landing_file.exists():
        return HTMLResponse(
            content=landing_file.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )
    return chat_page()


@app.get("/chat", response_class=HTMLResponse)
def chat_page():
    index_file = ROOT / "templates" / "index.html"

    if index_file.exists():
        return HTMLResponse(
            content=index_file.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    return """
    <html>
        <head>
            <title>Medical AI Chatbot</title>
        </head>
        <body>
            <h2>Medical AI Chatbot API</h2>
            <p>Backend is running successfully.</p>
            <p>Visit <a href="/docs">/docs</a> to test the API.</p>
        </body>
    </html>
    """


@app.get("/api/health")
def health():

    try:
        collection = get_collection()
        stored_chunks = collection.count()

        return {
            "status": "ok",
            "embedding_model": "all-MiniLM-L6-v2",
            "vector_database": "ChromaDB",
            "stored_chunks": stored_chunks,
            "language_model": f"Ollama - {settings.ollama_chat_model}",
            "vision_model": settings.ollama_vision_model,
            "vision_available": check_ollama_vision_available(),
            "web_search": bool(settings.tavily_api_key)
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Knowledge database unavailable: {str(exc)}"
        )


@app.post("/api/conversations")
def api_create_conversation(
    payload: ConversationCreateRequest | None = None,
    authorization: str | None = Header(default=None),
):
    auth(authorization)
    title = payload.title if payload else "New Chat"
    conv = create_conversation(title=title)
    return {"conversation": conv}


@app.get("/api/conversations")
def api_list_conversations(authorization: str | None = Header(default=None)):
    auth(authorization)
    return {"conversations": list_conversations()}


@app.get("/api/conversations/{conversation_id}")
def api_get_conversation(
    conversation_id: str,
    authorization: str | None = Header(default=None),
):
    auth(authorization)
    try:
        cid = validate_conversation_id(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    data = get_conversation(cid)
    if not data:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return data


@app.patch("/api/conversations/{conversation_id}")
def api_update_conversation(
    conversation_id: str,
    payload: ConversationUpdateRequest,
    authorization: str | None = Header(default=None),
):
    auth(authorization)
    try:
        cid = validate_conversation_id(conversation_id)
        updated = update_conversation_title(cid, payload.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation": updated}


@app.delete("/api/conversations/{conversation_id}")
def api_delete_conversation(
    conversation_id: str,
    authorization: str | None = Header(default=None),
):
    auth(authorization)
    try:
        cid = validate_conversation_id(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    deleted = delete_conversation(cid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "conversation_id": cid}


@app.post("/api/chat")
def chat(
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(
        default=None,
        alias="X-Conversation-ID"
    )
):

    auth(authorization)

    raw_question = payload.message.strip()
    if not raw_question and not payload.image_data:
        raise HTTPException(status_code=400, detail="Please enter a question or attach an image.")

    question = raw_question or "Please describe what is visible in this image and share relevant general health information."
    user_display_msg = raw_question or "Attached image for observation"

    raw_cid = (conversation_id or payload.conversation_id or "").strip()
    if raw_cid:
        try:
            thread_id = validate_conversation_id(raw_cid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    else:
        thread_id = str(uuid4())

    # Authoritative per-thread history from SQLite so reopened/refreshed threads retain exact context
    db_history = get_recent_history(thread_id, limit=6)
    if db_history:
        history = db_history
    else:
        history = [
            item
            for item in payload.history
            if item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
        ][:10]

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:
        observation, vision_warning = inspect_image(payload.image_data)

        if payload.image_data and not observation and vision_warning:
            early_answer = (
                f"I cannot inspect the attached image right now because {vision_warning}\n\n"
                "You can still ask text-based medical education questions without an image."
            )
            conv_meta = append_exchange(
                thread_id,
                user_display_msg,
                early_answer,
                sources=[],
                has_image=True,
            )
            return {
                "answer": early_answer,
                "sources": [],
                "tools": [],
                "vision_used": False,
                "vision_warning": vision_warning,
                "conversation_id": thread_id,
                "conversation": conv_meta,
            }

        state = graph.invoke(
            {
                "question": question,
                "history": history,
                "image_description": observation,
                "kb": [],
                "web": [],
                "answer": "",
                "route": ""
            },
            config=config
        )

        sources = [
            {
                "type": "pdf",
                "page": item["page"],
                "score": item["score"],
                "source": item["source"]
            }
            for item in state["kb"]
        ]

        sources.extend([
            {
                "type": "web",
                "url": item["url"],
                "title": item["title"]
            }
            for item in state["web"]
        ])

        tools_used = ["chromadb", "ollama"]

        if observation:
            tools_used.append("vision")

        if state["route"] == "web" and settings.tavily_api_key:
            tools_used.append("tavily")

        answer_text = state["answer"]
        if vision_warning:
            answer_text = f"Note: {vision_warning}\n\n{answer_text}"

        conv_meta = append_exchange(
            thread_id,
            user_display_msg,
            answer_text,
            sources=sources,
            has_image=bool(payload.image_data),
        )

        return {
            "answer": answer_text,
            "sources": sources,
            "tools": tools_used,
            "vision_used": bool(observation),
            "vision_warning": vision_warning,
            "conversation_id": thread_id,
            "conversation": conv_meta,
        }

    except HTTPException:
        raise
    except Exception as exc:

        print(
            "Chat error:",
            repr(exc),
            flush=True
        )

        raise HTTPException(
            status_code=502,
            detail="Chatbot failed. Check Ollama, ChromaDB and server logs."
        )
