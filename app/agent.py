
import sqlite3
from typing import TypedDict

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_ollama import ChatOllama
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

from tavily import TavilyClient

from app.config import settings
from app.knowledge import search_kb



SYSTEM = """You are MediCare AI, a friendly medical education assistant.
Your job is to answer the user's LATEST question directly in simple language using clear bullet points.

Critical rules:
- Always answer the user's CURRENT / LATEST question. Never repeat a previous answer unless the user explicitly asks to repeat it.
- Use prior conversation only as background context for follow-up questions (such as "explain the second point").
- Always answer educational questions about symptoms, causes, risk factors, diet, prevention, and general health topics. Do not refuse ordinary educational health questions.
- When asked about foods, fruits, or diet and diabetes, share evidence-based dietary guidance (such as whole, high-fiber, lower-glycemic fruits like berries, apples, pears, and citrus in balanced portions, while limiting fruit juices and added sugars). Never claim that fruits or foods cure or eliminate diabetes, and distinguish reducing the risk of developing Type 2 diabetes from managing existing diabetes.

Safety and citation guidelines:
- Provide educational information only, never a confirmed diagnosis, prescription, or medication dosage.
- For severe, sudden, or life-threatening symptoms, advise seeking immediate emergency medical care.
- Recommend consulting a qualified healthcare professional for personal medical evaluation.
- If an image observation is provided, treat it only as a visual description, never as a diagnosis, and note that a normal-looking image does not rule out disease.
- The retrieved PDF excerpts come from the 2002 Gale Encyclopedia of Medicine (a historical reference). Identify it as historical and cite pages as [PDF p.N].
- Cite any web results by their source URL.
- Only state facts supported by the retrieved context or established general medical knowledge; do not invent sources or clinical facts."""



class State(TypedDict):
    question: str
    history: list
    image_description: str
    kb: list
    web: list
    answer: str
    route: str


# Initialize the local model once, not on every question.
llm = ChatOllama(
    model=settings.ollama_chat_model,
    base_url=settings.ollama_base_url,
    temperature=0.1,
    num_predict=512,
    num_ctx=3072,
    keep_alive="10m"
)


# STEP 1: Retrieve relevant information from ChromaDB
def retrieve(state):
    question = state["question"].strip()
    lower_q = question.lower()

    # If the user asks a short follow-up referencing the previous answer, include the prior user topic for retrieval
    followup_markers = ("previous", "second point", "first point", "third point", "above", "that mean", "explain more", "elaborate")
    if any(m in lower_q for m in followup_markers) and state.get("history"):
        prior_users = [m["content"] for m in state["history"] if m.get("role") == "user" and m.get("content")]
        if prior_users:
            question = f"{prior_users[-1]} {question}"

    img_desc = (state.get("image_description") or "").strip()
    query = f"{question} {img_desc}".strip()

    results = search_kb(query, top_k=3)

    return {"kb": results}


# STEP 2: Decide whether web search is needed
def route(state):

    question = state["question"].lower()

    current_keywords = [
        "latest",
        "current",
        "2026",
        "guideline",
        "updated",
        "new treatment"
    ]

    needs_current_info = any(
        word in question for word in current_keywords
    )

    followup_markers = ("previous", "second point", "first point", "third point", "above", "that mean", "explain more", "elaborate")
    if any(m in question for m in followup_markers) and state["kb"]:
        return {"route": "answer"}

    weak_results = (
        not state["kb"]
        or state["kb"][0]["score"] < 0.62
    )

    if needs_current_info or weak_results:
        return {"route": "web"}

    return {"route": "answer"}


# STEP 3: Search the web using Tavily (optional)
def web_search(state):

    if not settings.tavily_api_key:
        return {"web": []}

    try:
        client = TavilyClient(
            api_key=settings.tavily_api_key
        )

        data = client.search(
            query=state["question"] + " clinical guidance",
            search_depth="basic",
            max_results=3
        )

        results = [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", "")[:800]
            }
            for item in data.get("results", [])
        ]

        return {"web": results}

    except Exception as e:
        print("Web search error:", e, flush=True)
        return {"web": []}


# STEP 4: Generate the answer using local Ollama
def answer(state):

    context = "\n".join(
        f"[PDF p.{item['page']} | 2002 Gale Encyclopedia (historical)] {item['text'][:600]}"
        for item in state["kb"]
    )

    websites = "\n".join(
        f"{item['title']} ({item['url']}): {item['content'][:500]}"
        for item in state.get("web", [])
    )

    # Condense prior history into a compact reference block so the 1B model does not copy-paste prior AIMessages
    recent_history = state.get("history", [])[-4:]
    is_followup = any(
        m in state["question"].lower()
        for m in ("previous", "second point", "first point", "third point", "above", "that mean", "explain more", "elaborate")
    )
    history_lines = []
    for msg in recent_history:
        role = msg.get("role", "")
        text_val = (msg.get("content") or "").strip()
        if not text_val:
            continue
        if role == "user":
            history_lines.append(f"Prior user question: {text_val[:220]}")
        elif role == "assistant":
            limit = 1200 if is_followup else 400
            history_lines.append(f"Prior assistant reply (for follow-up reference only): {text_val[:limit]}")

    history_block = "\n".join(history_lines) if history_lines else "None"
    image_obs = (state.get("image_description") or "").strip() or "None"

    user_message = (
        f"Conversation context:\n{history_block}\n\n"
        f"Visual observations (objective description only, not a diagnosis): {image_obs}\n\n"
        f"Historical medical PDF excerpts (2002 Gale Encyclopedia):\n"
        f"{context or 'No relevant PDF excerpts found.'}\n\n"
        f"External web results:\n"
        f"{websites or 'No external web results available.'}\n\n"
        f"CURRENT QUESTION TO ANSWER NOW:\n{state['question']}\n\n"
        "Instructions: Answer ONLY the CURRENT QUESTION above directly in simple language with clear bullet points. "
        "If the user asks to explain a point from your prior reply, explain that specific point clearly. "
        "Otherwise, do not repeat a previous answer. Cite PDF pages as [PDF p.N] when used."
    )

    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM),
            HumanMessage(content=user_message)
        ]
    )

    text = (response.content or "").strip()

    if state["kb"] and "[PDF p." not in text:
        pages = ", ".join(f"[PDF p.{item['page']}]" for item in state["kb"] if item.get("page") is not None)
        if pages:
            text += f"\n\nSource note: Information above references the historical 2002 Gale Encyclopedia of Medicine ({pages})."

    return {"answer": text}


# STEP 5: Build LangGraph workflow
builder = StateGraph(State)

builder.add_node("retrieve", retrieve)
builder.add_node("route", route)
builder.add_node("web", web_search)
builder.add_node("answer", answer)

builder.set_entry_point("retrieve")

builder.add_edge("retrieve", "route")

builder.add_conditional_edges(
    "route",
    lambda state: state["route"],
    {
        "web": "web",
        "answer": "answer"
    }
)

builder.add_edge("web", "answer")
builder.add_edge("answer", END)


# STEP 6: Persistent conversation memory using SQLite
conn = sqlite3.connect(
    "medical_memory.db",
    check_same_thread=False
)

memory = SqliteSaver(conn)

graph = builder.compile(
    checkpointer=memory
)
