"""
API Backend FastAPI — MAINTiDOC (Étape 4 — L4.2)
Centralise toutes les fonctionnalités de l'application pour Streamlit et le Bot Telegram :
  - GET  /health                   : État du serveur, Ollama et backend vectoriel
  - GET  /auth/whoami/{tg_id}      : Mapping Telegram ID -> identité applicative RBAC
  - POST /ask                      : Chat RAG multimodal avec mémoire multi-tours par session_id
  - POST /analyze                  : Recherche visuelle CLIP par image uploadée + synthèse agent
  - POST /reset/{session_id}       : Réinitialise la mémoire conversationnelle d'une session
  - POST /upload_pdf               : Upload et indexation multimodale d'un PDF dans la base locale
  - GET  /mcp/equipments           : Liste des équipements GMAO
  - GET  /mcp/history/{eq_id}      : Historique d'un équipement via MCP (RBAC vérifié)
  - GET  /mcp/tickets/{eq_id}      : Tickets ouverts d'un équipement via MCP (RBAC vérifié)
  - POST /mcp/draft                : Démarre le workflow LangGraph HITL (interruption avant création)
  - POST /mcp/approve              : Reprend le workflow avec approbation explicite (jeton HMAC)
  - POST /mcp/cancel               : Annule le brouillon en attente (aucun ticket créé)
  - GET  /mcp/audit                : Derniers événements du journal d'audit serveur MCP
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

from src.config import (
    DEFAULT_PDF_PATH,
    EMBEDDING_MODEL_NAME,
    OUTPUT_IMAGE_DIR,
    PG_TABLE_NAME,
    get_active_vector_backend,
    get_available_ollama_models,
)
from src.mcp_security import ROLE_PERMISSIONS, USER_ROLES
from src.mcp_server import MaintenanceDatabase

logger = logging.getLogger(__name__)

@asynccontextmanager
async def _lifespan(app: FastAPI):
    # Preload CLIP + warm up Ollama in background on server startup so first Telegram message has 0s cold-start
    threading.Thread(target=_get_agent, daemon=True).start()
    yield


app = FastAPI(
    title="MAINTiDOC — API RAG Multimodal, Agentique & MCP",
    version="4.0.0",
    description="Backend FastAPI unifiant le RAG multimodal CLIP/Qwen2.5 et le workflow LangGraph+MCP (HITL).",
    lifespan=_lifespan,
)

# Lazy singletons (avoid loading CLIP/Torch until first RAG request)
_agent = None
_agent_lock = threading.Lock()
_mcp_runner = None
_mcp_lock = threading.Lock()
_chat_sessions: Dict[str, List[Dict[str, str]]] = {}
_pending_threads: Dict[str, str] = {}  # session_id -> latest awaiting thread_id


def _get_agent():
    global _agent
    with _agent_lock:
        if _agent is None:
            from src.agent import MultimodalRAGAgent, warmup_ollama_async
            from src.tools import get_retriever

            provider = os.getenv("LLM_PROVIDER", "ollama")
            if provider in ("ollama", "auto"):
                warmup_ollama_async()
            get_retriever()
            _agent = MultimodalRAGAgent(provider=provider)
        _agent._ensure_live_llm()
        return _agent


def _get_mcp_runner():
    global _mcp_runner
    with _mcp_lock:
        if _mcp_runner is None:
            from src.mcp_workflow import MaintenanceWorkflowRunner

            _mcp_runner = MaintenanceWorkflowRunner()
        return _mcp_runner


# ------------------------------------------------------------------------------
# Identity Mapping (Telegram ID -> App User ID & RBAC)
# ------------------------------------------------------------------------------
def parse_telegram_user_map() -> Dict[str, str]:
    raw = os.getenv("TELEGRAM_ALLOWED_USERS", "").strip()
    mapping: Dict[str, str] = {}
    if not raw:
        return mapping
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        tg_id, app_user = entry.split(":", 1)
        tg_id = tg_id.strip()
        app_user = app_user.strip()
        if tg_id and app_user in USER_ROLES:
            mapping[tg_id] = app_user
    return mapping


def resolve_telegram_identity(telegram_user_id: Optional[str]) -> Dict[str, Any]:
    mapping = parse_telegram_user_map()
    allow_unmapped = os.getenv("TELEGRAM_ALLOW_UNMAPPED", "false").lower() in ("1", "true", "yes")
    default_user = os.getenv("TELEGRAM_DEFAULT_USER", "viewer_01").strip()

    if telegram_user_id and str(telegram_user_id) in mapping:
        user_id = mapping[str(telegram_user_id)]
        role = USER_ROLES[user_id]
        return {
            "authorized": True,
            "user_id": user_id,
            "role": role,
            "permissions": sorted(ROLE_PERMISSIONS.get(role, set())),
            "mapped": True,
        }

    if allow_unmapped and default_user in USER_ROLES:
        role = USER_ROLES[default_user]
        return {
            "authorized": True,
            "user_id": default_user,
            "role": role,
            "permissions": sorted(ROLE_PERMISSIONS.get(role, set())),
            "mapped": False,
        }

    return {
        "authorized": False,
        "user_id": None,
        "role": "unauthorized",
        "permissions": [],
        "mapped": False,
        "error": (
            f"Compte Telegram ({telegram_user_id}) non autorisé. "
            "Ajoutez '<telegram_id>:<user_id>' dans TELEGRAM_ALLOWED_USERS."
        ),
    }


def _require_user(user_id: str) -> str:
    clean = user_id.strip()
    if clean not in USER_ROLES:
        raise HTTPException(status_code=403, detail=f"Utilisateur inconnu ou non autorisé : '{clean}'.")
    return clean


# ------------------------------------------------------------------------------
# Request Schemas
# ------------------------------------------------------------------------------
class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Question de l'utilisateur")
    session_id: str = Field(default="default", description="Identifiant de session chat")
    top_k: int = Field(default=2, ge=1, le=8)
    user_id: str = Field(default="tech_01")


class DraftRequest(BaseModel):
    equipment_id: str = Field(..., min_length=2)
    issue_description: str = Field(..., min_length=3)
    user_id: str = Field(default="tech_01")
    session_id: str = Field(default="default")
    use_llm: bool = Field(default=False)


class ApproveRequest(BaseModel):
    thread_id: Optional[str] = None
    session_id: str = Field(default="default")
    user_id: str = Field(default="tech_01")


class CancelRequest(BaseModel):
    thread_id: Optional[str] = None
    session_id: str = Field(default="default")
    user_id: str = Field(default="tech_01")
    reason: str = Field(default="Annulé par l'utilisateur depuis Telegram/API.")


# ------------------------------------------------------------------------------
# Core & RAG Endpoints
# ------------------------------------------------------------------------------
@app.get("/health")
def health():
    models = get_available_ollama_models(os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    return {
        "status": "ok",
        "ollama_reachable": bool(models),
        "ollama_models": models,
        "vector_backend": get_active_vector_backend(),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "default_pdf": DEFAULT_PDF_PATH.name,
    }


@app.get("/auth/whoami/{telegram_user_id}")
def whoami(telegram_user_id: str):
    return resolve_telegram_identity(telegram_user_id)


@app.post("/reset/{session_id}")
def reset_session(session_id: str):
    _chat_sessions.pop(session_id, None)
    return {"status": "ok", "session_id": session_id, "message": "Historique de conversation réinitialisé."}


@app.post("/ask")
def ask_agent(req: AskRequest):
    _require_user(req.user_id)
    agent = _get_agent()
    history = list(_chat_sessions.get(req.session_id, []))

    step = agent.retrieve_step(req.query.strip(), top_k=req.top_k, chat_history=history)
    if step.get("is_greeting"):
        answer = step["direct_answer"]
        retrieved_items = []
    else:
        chunks = list(agent.stream_synthesis(step["trajectory"], chat_history=history))
        answer = "".join(chunks).strip()
        retrieved_items = step.get("retrieved_items", [])

    # Update rolling conversation memory (keep last 10 messages in API memory)
    history.append({"role": "user", "content": req.query.strip()})
    history.append({"role": "assistant", "content": answer})
    _chat_sessions[req.session_id] = history[-10:]

    images = [
        {
            "page": it.get("page"),
            "caption": it.get("caption"),
            "image_path": it.get("image_path"),
            "score": round(float(it.get("score", 0.0)), 4),
        }
        for it in retrieved_items
        if it.get("type") == "image" and it.get("image_path") and Path(it["image_path"]).exists()
    ]
    sources = [
        {
            "type": it.get("type"),
            "page": it.get("page"),
            "score": round(float(it.get("score", 0.0)), 4),
            "caption": it.get("caption"),
        }
        for it in retrieved_items
    ]

    return {
        "status": "ok",
        "session_id": req.session_id,
        "answer": answer,
        "llm_active": type(agent.llm).__name__,
        "sources": sources,
        "images": images,
        "history_length": len(_chat_sessions[req.session_id]),
    }


@app.post("/ask_stream")
def ask_agent_stream(req: AskRequest):
    """Stream NDJSON events (`meta`, `token`, `done`) so Telegram can edit messages in real time."""
    _require_user(req.user_id)
    agent = _get_agent()
    history = list(_chat_sessions.get(req.session_id, []))
    clean_q = req.query.strip()

    def _event_gen():
        step = agent.retrieve_step(clean_q, top_k=req.top_k, chat_history=history)
        retrieved_items = [] if step.get("is_greeting") else step.get("retrieved_items", [])
        sources = [
            {
                "doc_name": it.get("doc_name"),
                "type": it.get("type"),
                "page": it.get("page"),
                "score": round(float(it.get("score", 0.0)), 4),
            }
            for it in retrieved_items
        ]
        images = [
            {
                "page": it.get("page"),
                "caption": it.get("caption"),
                "image_path": it.get("image_path"),
                "score": round(float(it.get("score", 0.0)), 4),
            }
            for it in retrieved_items
            if it.get("type") == "image" and it.get("image_path") and Path(it["image_path"]).exists()
        ]
        yield json.dumps({"event": "meta", "sources": sources, "images": images}, ensure_ascii=False) + "\n"

        if step.get("is_greeting"):
            answer = step["direct_answer"]
            yield json.dumps({"event": "token", "text": answer}, ensure_ascii=False) + "\n"
        else:
            collected: List[str] = []
            for tok in agent.stream_synthesis(step["trajectory"], chat_history=history):
                collected.append(tok)
                yield json.dumps({"event": "token", "text": tok}, ensure_ascii=False) + "\n"
            answer = "".join(collected).strip()

        history.append({"role": "user", "content": clean_q})
        history.append({"role": "assistant", "content": answer})
        _chat_sessions[req.session_id] = history[-10:]
        yield json.dumps({"event": "done", "answer": answer}, ensure_ascii=False) + "\n"

    return StreamingResponse(_event_gen(), media_type="application/x-ndjson")


@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    question: str = Form(default=""),
    session_id: str = Form(default="default"),
    top_k: int = Form(default=3),
    user_id: str = Form(default="tech_01"),
):
    _require_user(user_id)
    temp_dir = Path("temp_queries")
    temp_dir.mkdir(exist_ok=True)
    safe_name = Path(file.filename or "query.jpg").name
    saved_path = temp_dir / safe_name

    with open(saved_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    agent = _get_agent()
    history = list(_chat_sessions.get(session_id, []))
    step = agent.retrieve_step(str(saved_path), top_k=top_k, chat_history=history)
    chunks = list(agent.stream_synthesis(step["trajectory"], chat_history=history))
    answer = "".join(chunks).strip()

    user_note = f"[Image: {safe_name}] {question}".strip()
    history.append({"role": "user", "content": user_note})
    history.append({"role": "assistant", "content": answer})
    _chat_sessions[session_id] = history[-10:]

    retrieved_items = step.get("retrieved_items", [])
    images = [
        {
            "page": it.get("page"),
            "caption": it.get("caption"),
            "image_path": it.get("image_path"),
            "score": round(float(it.get("score", 0.0)), 4),
        }
        for it in retrieved_items
        if it.get("type") == "image" and it.get("image_path") and Path(it["image_path"]).exists()
    ]
    return {
        "status": "ok",
        "answer": answer,
        "sources": [
            {"type": it.get("type"), "page": it.get("page"), "score": round(float(it.get("score", 0.0)), 4)}
            for it in retrieved_items
        ],
        "images": images,
    }


@app.post("/upload_pdf")
async def upload_and_index_pdf(
    file: UploadFile = File(...),
    user_id: str = Form(default="tech_01"),
):
    _require_user(user_id)
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés.")

    upload_dir = Path("uploaded_docs")
    upload_dir.mkdir(exist_ok=True)
    saved_path = upload_dir / filename
    with open(saved_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    from src.indexer import MultimodalIndexer

    indexer = MultimodalIndexer(
        pdf_path=saved_path,
        output_image_dir=OUTPUT_IMAGE_DIR,
        table_name=PG_TABLE_NAME,
    )
    res = indexer.run(force_reindex=True)
    return {
        "status": "ok",
        "document": filename,
        "stats": res.get("stats", {}),
    }


# ------------------------------------------------------------------------------
# MCP Maintenance & HITL Endpoints (Étape 3 + L4.2)
# ------------------------------------------------------------------------------
@app.get("/mcp/equipments")
def list_equipments():
    return {"status": "ok", "equipments": MaintenanceDatabase().list_equipments()}


@app.get("/mcp/history/{equipment_id}")
def mcp_history(equipment_id: str, user_id: str = Query(default="tech_01")):
    runner = _get_mcp_runner()
    return runner.mcp_client.get_equipment_history(equipment_id=equipment_id, user_id=user_id)


@app.get("/mcp/tickets/{equipment_id}")
def mcp_tickets(equipment_id: str, user_id: str = Query(default="tech_01")):
    runner = _get_mcp_runner()
    return runner.mcp_client.get_open_tickets(equipment_id=equipment_id, user_id=user_id)


@app.post("/mcp/draft")
def mcp_draft(req: DraftRequest):
    runner = _get_mcp_runner()
    run_res = runner.start_workflow(
        user_id=req.user_id,
        equipment_id=req.equipment_id,
        issue_description=req.issue_description,
        use_llm=req.use_llm,
    )
    if run_res.get("interrupted"):
        _pending_threads[req.session_id] = run_res["thread_id"]
    return run_res


@app.post("/mcp/approve")
def mcp_approve(req: ApproveRequest):
    tid = req.thread_id or _pending_threads.get(req.session_id)
    if not tid:
        raise HTTPException(status_code=404, detail="Aucun brouillon en attente d'approbation pour cette session.")
    runner = _get_mcp_runner()
    resumed = runner.approve_and_resume(thread_id=tid, approving_user_id=req.user_id)
    if _pending_threads.get(req.session_id) == tid:
        _pending_threads.pop(req.session_id, None)
    return resumed


@app.post("/mcp/cancel")
def mcp_cancel(req: CancelRequest):
    tid = req.thread_id or _pending_threads.get(req.session_id)
    if not tid:
        raise HTTPException(status_code=404, detail="Aucun brouillon en attente d'annulation pour cette session.")
    runner = _get_mcp_runner()
    resumed = runner.reject_and_resume(
        thread_id=tid,
        rejecting_user_id=req.user_id,
        reason=req.reason,
    )
    if _pending_threads.get(req.session_id) == tid:
        _pending_threads.pop(req.session_id, None)
    return resumed


@app.get("/mcp/audit")
def mcp_audit(limit: int = Query(default=15, ge=1, le=100)):
    return {"status": "ok", "logs": MaintenanceDatabase().get_recent_audit_logs(limit=limit)}

