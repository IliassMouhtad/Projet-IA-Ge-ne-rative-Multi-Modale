"""
Workflow Agentique LangGraph + MCP avec Approbation Humaine Explicite (HITL)
Étape 3 (L3.1, L3.4, L3.5) :
  - Graphe d'états et transitions contrôlées (LangGraph StateGraph + MemorySaver)
  - Consultation des outils MCP (`get_equipment_history`, `get_open_tickets`)
  - Génération structurée de brouillons de tickets (Pydantic `TicketDraft`)
  - Interruption explicite (`langgraph.types.interrupt`) avant toute création
  - Reprise contrôlée (`Command(resume=...)`) avec jeton HMAC lié au contenu exact & à l'utilisateur
  - Idempotence et contrôle d'accès RBAC vérifiés côté serveur MCP
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from src.mcp_client import MaintenanceMCPClient
from src.mcp_security import (
    check_permission,
    compute_idempotency_key,
    compute_ticket_content_hash,
    generate_approval_token,
)

logger = logging.getLogger(__name__)


class TicketDraft(BaseModel):
    """Brouillon structuré de ticket de maintenance soumis à validation humaine (L3.4)."""

    equipment_id: str = Field(..., description="Identifiant normalisé de l'équipement (ex: PUMP-101)")
    title: str = Field(..., description="Titre court et précis du ticket d'intervention")
    description: str = Field(..., description="Description technique fondée sur le symptôme et l'historique MCP")
    priority: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(default="MEDIUM")
    content_hash: str = Field(..., description="Empreinte SHA-256 du contenu exact approuvé")
    idempotency_key: str = Field(..., description="Clé d'idempotence empêchant les doublons")
    history_events_used: int = Field(default=0)
    open_tickets_found: int = Field(default=0)
    warning_existing_tickets: Optional[str] = Field(default=None)


class MaintenanceWorkflowState(TypedDict, total=False):
    user_id: str
    user_role: str
    equipment_id: str
    issue_description: str
    use_llm: bool

    access_allowed: bool
    history_result: Dict[str, Any]
    open_tickets_result: Dict[str, Any]
    ticket_draft: Dict[str, Any]

    human_decision: str  # "pending" | "approve" | "reject"
    approving_user_id: str
    approval_token: str
    rejection_reason: str

    creation_result: Dict[str, Any]
    status: str  # "running" | "awaiting_approval" | "created" | "cancelled" | "denied" | "error"
    error: str
    trace: List[str]


def _infer_priority(issue_description: str, equipment_status: str) -> Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
    text = f"{issue_description} {equipment_status}".lower()
    if any(k in text for k in ["incendie", "arrêt", "arret", "critique", "surchauffe", "urgence", "explosion"]):
        return "CRITICAL"
    if any(k in text for k in ["fuite", "vibration", "degraded", "anormal", "bruit", "pression", "panne"]):
        return "HIGH"
    if any(k in text for k in ["usure", "décalage", "maintenance", "contrôle"]):
        return "MEDIUM"
    return "LOW"


def _draft_with_ollama(
    equipment_id: str,
    equipment_name: str,
    issue_description: str,
    history: List[Dict[str, Any]],
    open_tickets: List[Dict[str, Any]],
) -> Optional[tuple[str, str]]:
    """Optional Qwen 2.5 (Ollama) drafting for richer French technical phrasing (no fine-tuning)."""
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from src.agent import get_llm, LocalReActReasoner

        llm = get_llm(provider="ollama")
        if isinstance(llm, LocalReActReasoner):
            return None

        hist_lines = "\n".join(
            f"- [{h['event_date']}] ({h['event_type']}) {h['summary']}"
            for h in history[:3]
        ) or "Aucun événement antérieur."
        open_lines = "\n".join(
            f"- {t['ticket_id']}: {t['title']}"
            for t in open_tickets[:3]
        ) or "Aucun ticket ouvert."

        messages = [
            SystemMessage(
                content=(
                    "Tu es un assistant de maintenance industrielle (MAINTiDOC). "
                    "Rédige un brouillon de ticket concis en français sur 2 lignes strictes :\n"
                    "TITRE: <titre court max 80 caractères>\n"
                    "DESCRIPTION: <description technique factuelle en 2-3 phrases incluant l'historique pertinent, "
                    "sans jamais garantir un diagnostic ni piloter la machine>"
                )
            ),
            HumanMessage(
                content=(
                    f"Équipement : {equipment_id} ({equipment_name})\n"
                    f"Anomalie signalée : {issue_description}\n"
                    f"Historique récent :\n{hist_lines}\n"
                    f"Tickets déjà ouverts :\n{open_lines}"
                )
            ),
        ]
        resp = llm.invoke(messages)
        content = str(getattr(resp, "content", "")).strip()
        title, desc = "", ""
        for line in content.splitlines():
            upper = line.strip().upper()
            if upper.startswith("TITRE:"):
                title = line.split(":", 1)[1].strip()
            elif upper.startswith("DESCRIPTION:"):
                desc = line.split(":", 1)[1].strip()
        if title and desc:
            return title[:100], desc
    except Exception as exc:
        logger.warning(f"Ollama ticket drafting skipped, using deterministic template: {exc}")
    return None


def build_maintenance_workflow(
    mcp_client: Optional[MaintenanceMCPClient] = None,
    checkpointer: Optional[MemorySaver] = None,
):
    """
    Construit et compile le graphe LangGraph contrôlé (L3.1).
    Transitions :
      START -> check_access
        ├─ (refusé)  -> END
        └─ (autorisé) -> consult_mcp
            ├─ (introuvable/erreur) -> END
            └─ (ok) -> draft_ticket -> human_approval [INTERRUPT]
                ├─ (approve) -> execute_create_ticket -> END
                └─ (reject)  -> cancel_ticket -> END
    """
    client = mcp_client or MaintenanceMCPClient()
    saver = checkpointer or MemorySaver()

    def check_access_node(state: MaintenanceWorkflowState) -> Dict[str, Any]:
        user_id = state["user_id"]
        eq_id = state["equipment_id"].strip().upper()
        trace = list(state.get("trace", []))

        read_check = check_permission(user_id, "read_history")
        if not read_check.allowed:
            trace.append(f"[check_access] REFUSÉ pour '{user_id}' : {read_check.reason}")
            return {
                "equipment_id": eq_id,
                "user_role": read_check.role,
                "access_allowed": False,
                "status": "denied",
                "error": read_check.reason,
                "trace": trace,
            }

        trace.append(f"[check_access] Utilisateur '{user_id}' (rôle={read_check.role}) autorisé en consultation pour {eq_id}.")
        return {
            "equipment_id": eq_id,
            "user_role": read_check.role,
            "access_allowed": True,
            "status": "running",
            "trace": trace,
        }

    def route_after_access(state: MaintenanceWorkflowState) -> str:
        return "consult_mcp" if state.get("access_allowed") else END

    def consult_mcp_node(state: MaintenanceWorkflowState) -> Dict[str, Any]:
        user_id = state["user_id"]
        eq_id = state["equipment_id"]
        trace = list(state.get("trace", []))

        history_res = client.get_equipment_history(equipment_id=eq_id, user_id=user_id)
        trace.append(
            f"[consult_mcp] MCP get_equipment_history('{eq_id}') -> status={history_res.get('status')}, "
            f"events={history_res.get('history_count', 0)}"
        )

        if history_res.get("status") != "ok":
            return {
                "history_result": history_res,
                "status": "error",
                "error": history_res.get("error", f"Impossible de consulter l'équipement {eq_id}."),
                "trace": trace,
            }

        tickets_res = client.get_open_tickets(equipment_id=eq_id, user_id=user_id)
        trace.append(
            f"[consult_mcp] MCP get_open_tickets('{eq_id}') -> status={tickets_res.get('status')}, "
            f"open_tickets={tickets_res.get('open_tickets_count', 0)}"
        )

        return {
            "history_result": history_res,
            "open_tickets_result": tickets_res,
            "trace": trace,
        }

    def route_after_consult(state: MaintenanceWorkflowState) -> str:
        if state.get("status") == "error":
            return END
        return "draft_ticket"

    def draft_ticket_node(state: MaintenanceWorkflowState) -> Dict[str, Any]:
        user_id = state["user_id"]
        eq_id = state["equipment_id"]
        issue = state["issue_description"].strip()
        history_res = state.get("history_result", {})
        tickets_res = state.get("open_tickets_result", {})
        trace = list(state.get("trace", []))

        equipment = history_res.get("equipment", {})
        eq_name = equipment.get("name", eq_id)
        eq_status = equipment.get("status", "UNKNOWN")
        history = history_res.get("history", [])
        open_tickets = tickets_res.get("open_tickets", [])

        priority = _infer_priority(issue, eq_status)

        title = ""
        description = ""
        if state.get("use_llm", False):
            llm_draft = _draft_with_ollama(eq_id, eq_name, issue, history, open_tickets)
            if llm_draft:
                title, description = llm_draft
                trace.append("[draft_ticket] Brouillon rédigé avec Qwen 2.5 (Ollama local).")

        if not title or not description:
            short_issue = issue[:65].rstrip(".")
            title = f"[{eq_id}] Intervention requise — {short_issue}"
            last_event = (
                f"Dernier événement ({history[0]['event_date']} - {history[0]['event_type']}): {history[0]['summary']}"
                if history
                else "Aucun historique récent enregistré."
            )
            description = (
                f"Équipement : {eq_id} ({eq_name}, état actuel : {eq_status}).\n"
                f"Anomalie signalée par {user_id} : {issue}\n"
                f"Contexte GMAO : {last_event}\n"
                f"Tickets ouverts existants : {len(open_tickets)}.\n"
                "Note : Proposition d'intervention soumise à validation humaine (aucun diagnostic garanti ni pilotage machine)."
            )
            trace.append("[draft_ticket] Brouillon structuré généré à partir du contexte MCP.")

        content_hash = compute_ticket_content_hash(eq_id, title, description)
        idem_key = compute_idempotency_key(eq_id, title, description, user_id)

        warning = None
        if open_tickets:
            ids = ", ".join(t["ticket_id"] for t in open_tickets)
            warning = f"Attention : {len(open_tickets)} ticket(s) déjà ouvert(s) sur {eq_id} ({ids}). Vérifiez l'absence de doublon."

        draft = TicketDraft(
            equipment_id=eq_id,
            title=title,
            description=description,
            priority=priority,
            content_hash=content_hash,
            idempotency_key=idem_key,
            history_events_used=len(history),
            open_tickets_found=len(open_tickets),
            warning_existing_tickets=warning,
        )

        trace.append(
            f"[draft_ticket] Brouillon prêt (priorité={draft.priority}, hash={draft.content_hash[:12]}..., idemp={draft.idempotency_key})."
        )
        return {
            "ticket_draft": draft.model_dump(),
            "human_decision": "pending",
            "status": "awaiting_approval",
            "trace": trace,
        }

    def human_approval_node(state: MaintenanceWorkflowState) -> Dict[str, Any]:
        """
        Interruption explicite LangGraph (HITL).
        Le graphe s'arrête ici et attend `Command(resume={decision, user_id, approval_token})`.
        """
        draft = state["ticket_draft"]
        trace = list(state.get("trace", []))
        trace.append("[human_approval] Workflow interrompu — en attente d'approbation humaine explicite.")

        resume_payload = interrupt(
            {
                "action": "approve_ticket_creation",
                "message": "Veuillez vérifier le brouillon ci-dessous et approuver ou annuler sa création via MCP.",
                "draft": draft,
                "requested_by": state["user_id"],
            }
        )

        decision = str(resume_payload.get("decision", "reject")).lower()
        approver = str(resume_payload.get("user_id", state["user_id"]))
        token = str(resume_payload.get("approval_token", ""))
        reason = str(resume_payload.get("reason", ""))

        trace.append(f"[human_approval] Décision humaine reçue : '{decision}' par '{approver}'.")
        return {
            "human_decision": decision,
            "approving_user_id": approver,
            "approval_token": token,
            "rejection_reason": reason,
            "trace": trace,
        }

    def route_after_approval(state: MaintenanceWorkflowState) -> str:
        if state.get("human_decision") == "approve":
            return "execute_create_ticket"
        return "cancel_ticket"

    def execute_create_ticket_node(state: MaintenanceWorkflowState) -> Dict[str, Any]:
        draft = state["ticket_draft"]
        approver = state.get("approving_user_id") or state["user_id"]
        token = state.get("approval_token", "")
        trace = list(state.get("trace", []))

        res = client.create_ticket(
            equipment_id=draft["equipment_id"],
            title=draft["title"],
            description=draft["description"],
            approval_token=token,
            user_id=approver,
        )

        outcome = res.get("status", "error")
        if outcome in ("created", "ok"):
            dup = res.get("duplicate_prevented", False)
            ticket_id = res.get("ticket", {}).get("ticket_id", "?")
            trace.append(
                f"[execute_create_ticket] MCP create_ticket -> {outcome} (ticket={ticket_id}, duplicate_prevented={dup})."
            )
            return {
                "creation_result": res,
                "status": "created",
                "trace": trace,
            }

        err = res.get("error", "Création refusée par le serveur MCP.")
        trace.append(f"[execute_create_ticket] MCP create_ticket BLOQUÉ ({outcome}) : {err}")
        return {
            "creation_result": res,
            "status": outcome,
            "error": err,
            "trace": trace,
        }

    def cancel_ticket_node(state: MaintenanceWorkflowState) -> Dict[str, Any]:
        reason = state.get("rejection_reason") or "Annulé explicitement par l'opérateur."
        trace = list(state.get("trace", []))
        trace.append(f"[cancel_ticket] Création annulée — aucun ticket créé ({reason}).")
        return {
            "status": "cancelled",
            "creation_result": {"status": "cancelled", "message": reason},
            "trace": trace,
        }

    builder = StateGraph(MaintenanceWorkflowState)
    builder.add_node("check_access", check_access_node)
    builder.add_node("consult_mcp", consult_mcp_node)
    builder.add_node("draft_ticket", draft_ticket_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("execute_create_ticket", execute_create_ticket_node)
    builder.add_node("cancel_ticket", cancel_ticket_node)

    builder.add_edge(START, "check_access")
    builder.add_conditional_edges("check_access", route_after_access, {"consult_mcp": "consult_mcp", END: END})
    builder.add_conditional_edges("consult_mcp", route_after_consult, {"draft_ticket": "draft_ticket", END: END})
    builder.add_edge("draft_ticket", "human_approval")
    builder.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {"execute_create_ticket": "execute_create_ticket", "cancel_ticket": "cancel_ticket"},
    )
    builder.add_edge("execute_create_ticket", END)
    builder.add_edge("cancel_ticket", END)

    return builder.compile(checkpointer=saver)


class MaintenanceWorkflowRunner:
    """Façade simple pour démarrer, inspecter et reprendre un thread LangGraph HITL."""

    def __init__(self, mcp_client: Optional[MaintenanceMCPClient] = None):
        self.mcp_client = mcp_client or MaintenanceMCPClient()
        self.checkpointer = MemorySaver()
        self.graph = build_maintenance_workflow(
            mcp_client=self.mcp_client,
            checkpointer=self.checkpointer,
        )

    def start_workflow(
        self,
        user_id: str,
        equipment_id: str,
        issue_description: str,
        thread_id: Optional[str] = None,
        use_llm: bool = False,
    ) -> Dict[str, Any]:
        tid = thread_id or f"maint-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": tid}}
        initial_state: MaintenanceWorkflowState = {
            "user_id": user_id,
            "equipment_id": equipment_id,
            "issue_description": issue_description,
            "use_llm": use_llm,
            "trace": [],
        }

        result = self.graph.invoke(initial_state, config=config)
        snapshot = self.graph.get_state(config)
        interrupted = bool(snapshot.next)

        interrupt_payload = None
        if "__interrupt__" in result and result["__interrupt__"]:
            first = result["__interrupt__"][0]
            interrupt_payload = getattr(first, "value", first)

        return {
            "thread_id": tid,
            "interrupted": interrupted,
            "next_nodes": list(snapshot.next),
            "interrupt_payload": interrupt_payload,
            "state": dict(snapshot.values),
        }

    def approve_and_resume(
        self,
        thread_id: str,
        approving_user_id: str,
        approval_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        draft = snapshot.values.get("ticket_draft", {})

        token = approval_token
        if token is None:
            token = generate_approval_token(
                user_id=approving_user_id,
                equipment_id=draft["equipment_id"],
                title=draft["title"],
                description=draft["description"],
                idempotency_key=draft.get("idempotency_key"),
            )

        self.graph.invoke(
            Command(
                resume={
                    "decision": "approve",
                    "user_id": approving_user_id,
                    "approval_token": token,
                }
            ),
            config=config,
        )
        final_snapshot = self.graph.get_state(config)
        return {
            "thread_id": thread_id,
            "interrupted": bool(final_snapshot.next),
            "approval_token": token,
            "state": dict(final_snapshot.values),
        }

    def reject_and_resume(
        self,
        thread_id: str,
        rejecting_user_id: str,
        reason: str = "Annulé par l'utilisateur avant création.",
    ) -> Dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        self.graph.invoke(
            Command(
                resume={
                    "decision": "reject",
                    "user_id": rejecting_user_id,
                    "reason": reason,
                }
            ),
            config=config,
        )
        final_snapshot = self.graph.get_state(config)
        return {
            "thread_id": thread_id,
            "interrupted": bool(final_snapshot.next),
            "state": dict(final_snapshot.values),
        }

