"""
Serveur MCP de Démonstration — Service de Maintenance (GMAO / CMMS)
Étape 3 (L3.2 & L3.5) :
  - Expose les 3 outils MCP demandés :
      1. get_equipment_history(equipment_id)
      2. get_open_tickets(equipment_id)
      3. create_ticket(equipment_id, title, description, approval_token)
  - Contrôle d'autorisation RBAC côté serveur (user_id).
  - Vérification cryptographique HMAC du jeton d'approbation lié au contenu exact et à l'utilisateur.
  - Idempotence persistante en SQLite pour empêcher les doublons de tickets.
  - Journalisation d'audit minimale.

Lancement standalone (stdio MCP) :
    python -m src.mcp_server
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is importable when launched as a subprocess
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass
from src.mcp_security import (
    check_permission,
    compute_idempotency_key,
    verify_approval_token,
)

DEFAULT_MCP_DB_PATH = _PROJECT_ROOT / os.getenv("MCP_DB_PATH", "maintenance_mcp.db")


class MaintenanceDatabase:
    """Persistent local SQLite store simulating a CMMS / GMAO maintenance backend."""

    def __init__(self, db_path: str | Path = DEFAULT_MCP_DB_PATH):
        self.db_path = Path(db_path)
        self._init_schema_and_seed()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema_and_seed(self):
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS equipments (
                    equipment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    family TEXT NOT NULL,
                    location TEXT NOT NULL,
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS equipment_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    equipment_id TEXT NOT NULL,
                    event_date TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    technician TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    parts_replaced TEXT
                );

                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    created_by TEXT NOT NULL,
                    approved_by TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    equipment_id TEXT,
                    outcome TEXT NOT NULL,
                    detail TEXT
                );
                """
            )

            # Seed realistic industrial equipment data once if empty
            count = conn.execute("SELECT COUNT(*) FROM equipments").fetchone()[0]
            if count == 0:
                conn.executemany(
                    "INSERT INTO equipments (equipment_id, name, family, location, status) VALUES (?, ?, ?, ?, ?)",
                    [
                        ("PUMP-101", "Pompe Centrifuge Haute Pression", "Pompes Hydrauliques", "Atelier A — Ligne 1", "DEGRADED"),
                        ("COMP-202", "Compresseur à Vis 45 kW", "Compresseurs Air", "Atelier B — Utilités", "OPERATIONAL"),
                        ("CONV-303", "Convoyeur Motorisé Tri-Axes", "Manutention", "Hall Logistique — Zone 3", "OPERATIONAL"),
                        ("TURB-404", "Turbine de Refroidissement T4", "Thermique", "Centrale — Bloc Nord", "MAINTENANCE"),
                    ],
                )
                conn.executemany(
                    """
                    INSERT INTO equipment_history (equipment_id, event_date, event_type, technician, summary, parts_replaced)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ("PUMP-101", "2026-09-14", "PREVENTIVE", "tech_01", "Inspection trimestrielle, alignement arbre moteur et contrôle pression sortie (12.4 bar).", "Joint spi #JS-42"),
                        ("PUMP-101", "2026-10-28", "CORRECTIVE", "tech_02", "Vibrations anormales détectées à 2800 tr/min (7.2 mm/s RMS). Remplacement roulement avant.", "Roulement SKF 6308-2RS"),
                        ("PUMP-101", "2026-11-19", "ALERT", "tech_01", "Légère fuite observée sur la garniture mécanique et hausse température palier à 78°C.", "Aucune"),
                        ("COMP-202", "2026-10-05", "PREVENTIVE", "tech_02", "Vidange huile synthétique et remplacement filtre séparateur air/huile.", "Filtre FS-202, Huile 15L"),
                        ("COMP-202", "2026-11-11", "INSPECTION", "sup_01", "Pression nominale 8.0 bar stable, température huile 71°C.", "Aucune"),
                        ("CONV-303", "2026-08-22", "CORRECTIVE", "tech_01", "Décalage bande transporteuse et usure galet tendeur droit.", "Galet GT-09"),
                        ("TURB-404", "2026-11-02", "CORRECTIVE", "tech_02", "Surchauffe sonde PT100 et encrassement échangeur thermique.", "Sonde PT100-B"),
                    ],
                )
                conn.executemany(
                    """
                    INSERT INTO tickets (ticket_id, equipment_id, title, description, status, created_by, approved_by, idempotency_key, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            "TCK-2026-0001",
                            "PUMP-101",
                            "Suivi vibrations palier arrière PUMP-101",
                            "Planifier une analyse vibratoire spectrale suite au remplacement du roulement avant.",
                            "OPEN",
                            "tech_02",
                            "sup_01",
                            "IDEMP-SEED-PUMP101-01",
                            "2026-11-20T09:15:00Z",
                        ),
                        (
                            "TCK-2026-0002",
                            "TURB-404",
                            "Nettoyage chimique échangeur TURB-404",
                            "Intervention programmée pour détartrage complet du circuit secondaire.",
                            "OPEN",
                            "tech_01",
                            "sup_01",
                            "IDEMP-SEED-TURB404-01",
                            "2026-11-25T14:30:00Z",
                        ),
                    ],
                )
            conn.commit()

    def log_audit(self, user_id: str, action: str, equipment_id: str, outcome: str, detail: str):
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (timestamp, user_id, action, equipment_id, outcome, detail)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, user_id, action, equipment_id, outcome, detail[:300]),
            )
            conn.commit()

    def list_equipments(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM equipments ORDER BY equipment_id").fetchall()
            return [dict(r) for r in rows]

    def get_equipment_history(self, equipment_id: str, user_id: str = "tech_01") -> Dict[str, Any]:
        eq_id = equipment_id.strip().upper()
        access = check_permission(user_id, "read_history")
        if not access.allowed:
            self.log_audit(user_id, "get_equipment_history", eq_id, "DENIED", access.reason)
            return {"status": "error", "error": access.reason, "equipment_id": eq_id}

        with self._connect() as conn:
            eq = conn.execute("SELECT * FROM equipments WHERE equipment_id = ?", (eq_id,)).fetchone()
            if not eq:
                self.log_audit(user_id, "get_equipment_history", eq_id, "NOT_FOUND", "Équipement inconnu")
                return {
                    "status": "not_found",
                    "error": f"Équipement '{eq_id}' introuvable dans la base GMAO.",
                    "equipment_id": eq_id,
                    "history": [],
                }
            rows = conn.execute(
                """
                SELECT event_date, event_type, technician, summary, parts_replaced
                FROM equipment_history
                WHERE equipment_id = ?
                ORDER BY event_date DESC, id DESC
                """,
                (eq_id,),
            ).fetchall()

        self.log_audit(user_id, "get_equipment_history", eq_id, "ALLOWED", f"{len(rows)} événements")
        return {
            "status": "ok",
            "equipment": dict(eq),
            "history_count": len(rows),
            "history": [dict(r) for r in rows],
        }

    def get_open_tickets(self, equipment_id: str, user_id: str = "tech_01") -> Dict[str, Any]:
        eq_id = equipment_id.strip().upper()
        access = check_permission(user_id, "read_tickets")
        if not access.allowed:
            self.log_audit(user_id, "get_open_tickets", eq_id, "DENIED", access.reason)
            return {"status": "error", "error": access.reason, "equipment_id": eq_id}

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT ticket_id, equipment_id, title, description, status, created_by, approved_by, created_at
                FROM tickets
                WHERE equipment_id = ? AND status = 'OPEN'
                ORDER BY created_at DESC
                """,
                (eq_id,),
            ).fetchall()

        self.log_audit(user_id, "get_open_tickets", eq_id, "ALLOWED", f"{len(rows)} tickets ouverts")
        return {
            "status": "ok",
            "equipment_id": eq_id,
            "open_tickets_count": len(rows),
            "open_tickets": [dict(r) for r in rows],
        }

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        user_id: str = "tech_01",
    ) -> Dict[str, Any]:
        eq_id = equipment_id.strip().upper()
        clean_title = title.strip()
        clean_desc = description.strip()

        # 1. Server-side RBAC check
        access = check_permission(user_id, "create_ticket")
        if not access.allowed:
            self.log_audit(user_id, "create_ticket", eq_id, "DENIED", access.reason)
            return {"status": "denied", "error": access.reason}

        # 2. Verify cryptographic approval token bound to exact content & user
        is_valid, reason, token_idem_key = verify_approval_token(
            approval_token=approval_token,
            user_id=user_id,
            equipment_id=eq_id,
            title=clean_title,
            description=clean_desc,
        )
        if not is_valid:
            self.log_audit(user_id, "create_ticket", eq_id, "REJECTED_TOKEN", reason)
            return {"status": "rejected", "error": reason}

        idem_key = token_idem_key or compute_idempotency_key(eq_id, clean_title, clean_desc, user_id)

        with self._connect() as conn:
            # 3. Ensure equipment exists
            eq = conn.execute("SELECT 1 FROM equipments WHERE equipment_id = ?", (eq_id,)).fetchone()
            if not eq:
                msg = f"Équipement '{eq_id}' inexistant."
                self.log_audit(user_id, "create_ticket", eq_id, "NOT_FOUND", msg)
                return {"status": "not_found", "error": msg}

            # 4. Idempotency check: prevent duplicate tickets
            existing = conn.execute(
                """
                SELECT ticket_id, equipment_id, title, description, status, created_by, approved_by, idempotency_key, created_at
                FROM tickets
                WHERE idempotency_key = ?
                """,
                (idem_key,),
            ).fetchone()
            if existing:
                self.log_audit(
                    user_id,
                    "create_ticket",
                    eq_id,
                    "DUPLICATE_PREVENTED",
                    f"Idempotency hit -> {existing['ticket_id']}",
                )
                return {
                    "status": "ok",
                    "duplicate_prevented": True,
                    "message": f"Doublon évité (idempotence) : le ticket {existing['ticket_id']} existe déjà pour ce brouillon approuvé.",
                    "ticket": dict(existing),
                }

            # 5. Create new ticket
            ticket_id = f"TCK-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
            created_at = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO tickets (ticket_id, equipment_id, title, description, status, created_by, approved_by, idempotency_key, created_at)
                VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?, ?)
                """,
                (ticket_id, eq_id, clean_title, clean_desc, user_id, user_id, idem_key, created_at),
            )
            conn.commit()

            created = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()

        self.log_audit(user_id, "create_ticket", eq_id, "CREATED", f"Ticket {ticket_id} créé (idemp={idem_key})")
        return {
            "status": "created",
            "duplicate_prevented": False,
            "message": f"Ticket {ticket_id} créé avec succès après validation humaine.",
            "ticket": dict(created),
        }

    def get_recent_audit_logs(self, limit: int = 15) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT timestamp, user_id, action, equipment_id, outcome, detail FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]


# ==============================================================================
# Official MCP Server Definition (compatible mcp 2.x MCPServer & 1.x FastMCP)
# ==============================================================================
mcp = _MCPServerClass("MAINTiDOC-Maintenance-MCP")
_db = MaintenanceDatabase()


@mcp.tool()
def get_equipment_history(equipment_id: str, user_id: str = "tech_01") -> str:
    """
    Consulte l'historique de maintenance (interventions préventives, correctives et alertes)
    d'un équipement industriel identifié par equipment_id.
    """
    result = _db.get_equipment_history(equipment_id=equipment_id, user_id=user_id)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def get_open_tickets(equipment_id: str, user_id: str = "tech_01") -> str:
    """
    Retourne les tickets de maintenance actuellement ouverts (OPEN) pour equipment_id.
    """
    result = _db.get_open_tickets(equipment_id=equipment_id, user_id=user_id)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    user_id: str = "tech_01",
) -> str:
    """
    Crée un ticket de maintenance dans le système GMAO UNIQUEMENT si :
      - l'utilisateur (user_id) possède les droits RBAC requis côté serveur,
      - approval_token est valide et signé pour le contenu exact (equipment_id, title, description) et l'utilisateur,
      - aucun doublon n'existe déjà (idempotence garantie).
    """
    result = _db.create_ticket(
        equipment_id=equipment_id,
        title=title,
        description=description,
        approval_token=approval_token,
        user_id=user_id,
    )
    return json.dumps(result, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")

