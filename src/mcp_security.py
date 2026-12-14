"""
Security, RBAC Authorization, Content-Bound Approval Tokens, and Idempotency
for the Maintenance MCP Server (Étape 3 — L3.5).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple

# Server-side HMAC secret (override via MCP_APPROVAL_SECRET in .env in production)
_DEFAULT_SECRET = "maintidoc-local-mcp-approval-secret-v3"


def _get_secret() -> bytes:
    return os.getenv("MCP_APPROVAL_SECRET", _DEFAULT_SECRET).encode("utf-8")


# Simulated directory of authorized users & RBAC permissions
USER_ROLES: Dict[str, str] = {
    "tech_01": "technician",
    "tech_02": "technician",
    "sup_01": "supervisor",
    "viewer_01": "viewer",
}

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "supervisor": {"read_history", "read_tickets", "create_ticket"},
    "technician": {"read_history", "read_tickets", "create_ticket"},
    "viewer": {"read_history", "read_tickets"},
}


@dataclass(frozen=True)
class AccessCheckResult:
    allowed: bool
    user_id: str
    role: str
    reason: str


def check_permission(user_id: str, action: str) -> AccessCheckResult:
    """Server-side RBAC check for a given user_id and action."""
    role = USER_ROLES.get(user_id)
    if not role:
        return AccessCheckResult(
            allowed=False,
            user_id=user_id,
            role="unknown",
            reason=f"Utilisateur inconnu ou non autorisé : '{user_id}'.",
        )
    perms = ROLE_PERMISSIONS.get(role, set())
    if action not in perms:
        return AccessCheckResult(
            allowed=False,
            user_id=user_id,
            role=role,
            reason=f"Accès refusé : le rôle '{role}' de '{user_id}' n'est pas autorisé pour '{action}'.",
        )
    return AccessCheckResult(
        allowed=True,
        user_id=user_id,
        role=role,
        reason="Autorisé.",
    )


def compute_ticket_content_hash(
    equipment_id: str,
    title: str,
    description: str,
) -> str:
    """Compute a deterministic SHA-256 hash of the exact ticket content."""
    canonical = json.dumps(
        {
            "equipment_id": equipment_id.strip().upper(),
            "title": title.strip(),
            "description": description.strip(),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_idempotency_key(
    equipment_id: str,
    title: str,
    description: str,
    user_id: str,
) -> str:
    """Deterministic idempotency key preventing duplicate ticket creation for the same draft."""
    base = f"{user_id.strip()}|{compute_ticket_content_hash(equipment_id, title, description)}"
    return "IDEMP-" + hashlib.sha256(base.encode("utf-8")).hexdigest()[:16].upper()


def generate_approval_token(
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
    ttl_seconds: int = 900,
    idempotency_key: Optional[str] = None,
) -> str:
    """
    Generate a signed HMAC-SHA256 approval token bound to:
      - the exact approving user_id
      - the exact ticket content (equipment_id, title, description) via SHA-256
      - the idempotency_key
      - an expiration timestamp (TTL)
    """
    content_hash = compute_ticket_content_hash(equipment_id, title, description)
    idem_key = idempotency_key or compute_idempotency_key(equipment_id, title, description, user_id)
    payload = {
        "u": user_id,
        "h": content_hash,
        "k": idem_key,
        "exp": int(time.time()) + ttl_seconds,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii")
    sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_approval_token(
    approval_token: str,
    user_id: str,
    equipment_id: str,
    title: str,
    description: str,
) -> Tuple[bool, str, Optional[str]]:
    """
    Verify an approval_token on the MCP server side.
    Returns: (is_valid, message, idempotency_key)
    """
    if not approval_token or "." not in approval_token:
        return False, "Jeton d'approbation manquant ou mal formé.", None

    try:
        payload_b64, provided_sig = approval_token.rsplit(".", 1)
    except ValueError:
        return False, "Format du jeton d'approbation invalide.", None

    expected_sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, provided_sig):
        return False, "Signature du jeton d'approbation invalide (falsification détectée).", None

    try:
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
    except Exception:
        return False, "Impossible de décoder le jeton d'approbation.", None

    if int(time.time()) > int(payload.get("exp", 0)):
        return False, "Le jeton d'approbation a expiré. Veuillez renouveler la validation humaine.", None

    if payload.get("u") != user_id:
        return (
            False,
            f"Jeton d'approbation non valide pour l'utilisateur '{user_id}' (émis pour '{payload.get('u')}').",
            None,
        )

    expected_hash = compute_ticket_content_hash(equipment_id, title, description)
    if payload.get("h") != expected_hash:
        return (
            False,
            "Le contenu du ticket (équipement, titre ou description) ne correspond pas au brouillon approuvé.",
            None,
        )

    return True, "Approbation vérifiée.", payload.get("k")

