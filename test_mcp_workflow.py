"""
Tests Automatisés de Bout en Bout — Étape 3 : Orchestration LangGraph & MCP (L3.6)
Vérifie :
  1. Découverte des 3 outils MCP sur le serveur FastMCP (`stdio`)
  2. Scénario nominal : consultation historique + tickets ouverts -> brouillon ->
     interruption LangGraph (aucun ticket créé avant validation) -> approbation humaine -> création
  3. Scénario d'annulation humaine : rejet -> aucun ticket créé
  4. Sécurité : falsification du contenu après approbation -> rejeté côté serveur MCP
  5. Sécurité RBAC : utilisateur en lecture seule (`viewer_01`) -> bloqué côté serveur MCP
  6. Idempotence : double soumission du même brouillon approuvé -> 1 seul ticket créé
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.mcp_client import MaintenanceMCPClient
from src.mcp_security import generate_approval_token
from src.mcp_workflow import MaintenanceWorkflowRunner


def main():
    print("=" * 80)
    print("  TESTS END-TO-END — ÉTAPE 3 : LANGGRAPH HITL & SERVEUR MCP (L3.1 -> L3.6)")
    print("=" * 80)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = Path(tmpdir) / "test_maintenance_mcp.db"
        client = MaintenanceMCPClient(db_path=test_db)
        runner = MaintenanceWorkflowRunner(mcp_client=client)

        # ------------------------------------------------------------------
        # TEST 1 : Découverte des outils exposés par le serveur MCP (L3.2 / L3.3)
        # ------------------------------------------------------------------
        print("\n[TEST 1] Découverte des outils sur le serveur MCP (JSON-RPC stdio)...")
        tools = client.list_tools()
        tool_names = {t["name"] for t in tools}
        expected = {"get_equipment_history", "get_open_tickets", "create_ticket"}
        assert expected.issubset(tool_names), f"Outils manquants: {expected - tool_names}"
        print(f"  OK — Outils MCP découverts : {sorted(tool_names)}")

        # ------------------------------------------------------------------
        # TEST 2 : Happy Path + Interruption LangGraph + Approbation Humaine
        # ------------------------------------------------------------------
        print("\n[TEST 2] Workflow LangGraph complet avec interruption HITL (PUMP-101)...")
        before_tickets = client.get_open_tickets("PUMP-101", user_id="tech_01")
        initial_count = before_tickets["open_tickets_count"]

        start_res = runner.start_workflow(
            user_id="tech_01",
            equipment_id="PUMP-101",
            issue_description="Fuite sur garniture mécanique et température palier à 82°C.",
            use_llm=False,
        )
        assert start_res["interrupted"] is True, "Le workflow doit être interrompu avant création !"
        assert start_res["state"]["status"] == "awaiting_approval"
        draft = start_res["state"]["ticket_draft"]
        assert draft["equipment_id"] == "PUMP-101"
        assert draft["history_events_used"] >= 1

        # Vérifier qu'AUCUN ticket n'a été créé pendant l'interruption
        mid_tickets = client.get_open_tickets("PUMP-101", user_id="tech_01")
        assert mid_tickets["open_tickets_count"] == initial_count, "Un ticket a été créé avant approbation !"
        print(f"  OK — Interruption vérifiée (thread={start_res['thread_id']}, brouillon prêt, 0 ticket créé).")

        # Approbation humaine explicite et reprise du graphe
        resume_res = runner.approve_and_resume(
            thread_id=start_res["thread_id"],
            approving_user_id="tech_01",
        )
        assert resume_res["interrupted"] is False
        assert resume_res["state"]["status"] == "created"
        created_ticket = resume_res["state"]["creation_result"]["ticket"]
        after_tickets = client.get_open_tickets("PUMP-101", user_id="tech_01")
        assert after_tickets["open_tickets_count"] == initial_count + 1
        print(f"  OK — Ticket créé après approbation explicite : {created_ticket['ticket_id']}")

        # ------------------------------------------------------------------
        # TEST 3 : Idempotence (prévention des doublons)
        # ------------------------------------------------------------------
        print("\n[TEST 3] Test d'idempotence (resoumission du même brouillon approuvé)...")
        dup_res = client.create_ticket(
            equipment_id=draft["equipment_id"],
            title=draft["title"],
            description=draft["description"],
            approval_token=resume_res["approval_token"],
            user_id="tech_01",
        )
        assert dup_res["duplicate_prevented"] is True
        assert dup_res["ticket"]["ticket_id"] == created_ticket["ticket_id"]
        after_dup = client.get_open_tickets("PUMP-101", user_id="tech_01")
        assert after_dup["open_tickets_count"] == initial_count + 1
        print(f"  OK — Doublon bloqué par idempotence (ticket conservé : {dup_res['ticket']['ticket_id']}).")

        # ------------------------------------------------------------------
        # TEST 4 : Annulation humaine (rejet -> aucun ticket créé)
        # ------------------------------------------------------------------
        print("\n[TEST 4] Annulation humaine explicite (COMP-202)...")
        comp_before = client.get_open_tickets("COMP-202", user_id="tech_01")["open_tickets_count"]
        cancel_start = runner.start_workflow(
            user_id="tech_01",
            equipment_id="COMP-202",
            issue_description="Bruit léger au démarrage du compresseur.",
            use_llm=False,
        )
        assert cancel_start["interrupted"] is True
        cancel_end = runner.reject_and_resume(
            thread_id=cancel_start["thread_id"],
            rejecting_user_id="tech_01",
            reason="Fausse alerte confirmée sur place.",
        )
        assert cancel_end["state"]["status"] == "cancelled"
        comp_after = client.get_open_tickets("COMP-202", user_id="tech_01")["open_tickets_count"]
        assert comp_after == comp_before
        print("  OK — Workflow annulé proprement, aucun ticket créé.")

        # ------------------------------------------------------------------
        # TEST 5 : Altération du contenu / Jeton invalide -> bloqué côté serveur
        # ------------------------------------------------------------------
        print("\n[TEST 5] Vérification liaison cryptographique contenu <-> jeton...")
        valid_token = generate_approval_token(
            user_id="tech_01",
            equipment_id="CONV-303",
            title="Titre approuvé",
            description="Description approuvée",
        )
        tampered = client.create_ticket(
            equipment_id="CONV-303",
            title="Titre MODIFIÉ après approbation",
            description="Description approuvée",
            approval_token=valid_token,
            user_id="tech_01",
        )
        assert tampered["status"] == "rejected"
        wrong_user = client.create_ticket(
            equipment_id="CONV-303",
            title="Titre approuvé",
            description="Description approuvée",
            approval_token=valid_token,
            user_id="tech_02",
        )
        assert wrong_user["status"] == "rejected"
        print("  OK — Falsification de contenu et usurpation d'utilisateur bloquées côté serveur MCP.")

        # ------------------------------------------------------------------
        # TEST 6 : Contrôle d'accès RBAC (viewer_01 lecture seule bloqué)
        # ------------------------------------------------------------------
        print("\n[TEST 6] Contrôle d'accès RBAC côté serveur (viewer_01 lecture seule)...")
        viewer_start = runner.start_workflow(
            user_id="viewer_01",
            equipment_id="CONV-303",
            issue_description="Usure bande transporteuse.",
            use_llm=False,
        )
        assert viewer_start["interrupted"] is True  # Lecture autorisée
        viewer_end = runner.approve_and_resume(
            thread_id=viewer_start["thread_id"],
            approving_user_id="viewer_01",
        )
        assert viewer_end["state"]["status"] == "denied"
        print(f"  OK — Création refusée pour viewer_01 : {viewer_end['state']['error']}")

    print("\n" + "=" * 80)
    print("  TOUS LES TESTS DE L'ÉTAPE 3 (MCP + LANGGRAPH HITL) ONT RÉUSSI (6/6) !")
    print("=" * 80)


if __name__ == "__main__":
    main()

