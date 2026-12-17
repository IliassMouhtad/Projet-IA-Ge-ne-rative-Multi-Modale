# Étape 3 — Orchestration Agentique LangGraph & Serveur MCP (L3.1)

Ce document décrit le graphe d'états et de transitions LangGraph, le serveur MCP de maintenance, le client MCP intégré, la génération de brouillons de tickets, la validation humaine explicite (*Human-in-the-Loop*) et les contrôles de sécurité/idempotence réalisés pour l'**Étape 3 (Semaine 4)** sans fine-tuning.

---

## 1. Correspondance avec les Livrables

| Référence | Livrable attendu | Implémentation dans le projet |
|---|---|---|
| **L3.1** | Workflow LangGraph documenté | `src/mcp_workflow.py` + `docs/ETAPE3_WORKFLOW_MCP.md` |
| **L3.2** | Serveur MCP de démonstration | `src/mcp_server.py` (FastMCP officiel sur `stdio`, persistance SQLite `maintenance_mcp.db`) |
| **L3.3** | Client MCP intégré | `src/mcp_client.py` (`mcp.ClientSession` + `stdio_client`) |
| **L3.4** | Génération de brouillons de tickets | Modèle Pydantic `TicketDraft` dans `src/mcp_workflow.py` |
| **L3.5** | Validation humaine et contrôles d'accès | `langgraph.types.interrupt()` + `MemorySaver` + `src/mcp_security.py` (RBAC, HMAC-SHA256, idempotence) |
| **L3.6** | Démonstration de bout en bout | Onglet Streamlit `🎫 Maintenance & MCP (Étape 3)` dans `app.py` + suite `test_mcp_workflow.py` |

---

## 2. Graphe d'États et de Transitions (LangGraph)

```mermaid
flowchart TD
    S([START]) --> A["check_access<br/>Vérification RBAC lecture"]
    A -->|Non autorisé| E1([END : denied])
    A -->|Autorisé| B["consult_mcp<br/>MCP get_equipment_history<br/>+ MCP get_open_tickets"]
    B -->|Équipement introuvable / erreur| E2([END : error])
    B -->|OK| C["draft_ticket<br/>Génération TicketDraft Pydantic<br/>+ SHA-256 + idempotency_key"]
    C --> D{"human_approval<br/>⏸️ LangGraph interrupt()"}
    D -->|Command resume: reject| F["cancel_ticket<br/>Aucun ticket créé"]
    D -->|Command resume: approve + approval_token| G["execute_create_ticket<br/>MCP create_ticket(...)<br/>RBAC + HMAC + Idempotence"]
    F --> E3([END : cancelled])
    G --> E4([END : created / denied / rejected])
```

### Règles de transition
1. **`check_access`** : vérifie que `user_id` existe dans le référentiel RBAC et dispose de la permission `read_history`.
2. **`consult_mcp`** : invoque le serveur MCP via JSON-RPC (`stdio`) pour récupérer l'historique d'interventions (`get_equipment_history`) et les tickets ouverts (`get_open_tickets`).
3. **`draft_ticket`** : produit un objet `TicketDraft` (Pydantic) incluant `equipment_id`, `title`, `description`, `priority`, l'empreinte `content_hash` (SHA-256) et `idempotency_key`. Si `use_llm=True`, la formulation est enrichie par `qwen2.5:3b` (Ollama local) sans fine-tuning.
4. **`human_approval`** : exécute `interrupt(...)` et sauvegarde l'état du thread dans le checkpointer `MemorySaver`. **Aucune écriture n'est effectuée en base GMAO avant reprise explicite.**
5. **`execute_create_ticket` / `cancel_ticket`** :
   - En cas d'annulation (`decision="reject"`), le graphe passe par `cancel_ticket` et se termine sans effet de bord.
   - En cas d'approbation (`decision="approve"`), le graphe transmet `approval_token` au serveur MCP via `create_ticket(...)`.

---

## 3. Outils Exposés par le Serveur MCP (`src/mcp_server.py`)

| Outil MCP | Signature | Contrôle serveur |
|---|---|---|
| `get_equipment_history` | `(equipment_id: str, user_id: str = "tech_01")` | RBAC `read_history` + audit |
| `get_open_tickets` | `(equipment_id: str, user_id: str = "tech_01")` | RBAC `read_tickets` + audit |
| `create_ticket` | `(equipment_id: str, title: str, description: str, approval_token: str, user_id: str = "tech_01")` | RBAC `create_ticket` + vérification HMAC du contenu exact & utilisateur + idempotence SQLite + audit |

---

## 4. Sécurité, Approbation Liée au Contenu & Idempotence (`src/mcp_security.py`)

- **Contrôle d'accès RBAC côté serveur** :
  - `technician` (`tech_01`, `tech_02`) et `supervisor` (`sup_01`) : lecture + création après approbation.
  - `viewer` (`viewer_01`) : lecture seule — toute tentative de `create_ticket` est bloquée côté serveur MCP (`status="denied"`).
- **Jeton d'approbation HMAC-SHA256** :
  - Signe `{u: user_id, h: SHA256(equipment_id, title, description), k: idempotency_key, exp: timestamp}`.
  - Toute altération du titre, de la description, de l'équipement ou de l'utilisateur après approbation entraîne un rejet immédiat (`status="rejected"`).
- **Idempotence** :
  - La colonne `idempotency_key` possède une contrainte `UNIQUE` en base SQLite (`tickets`).
  - Un second appel avec le même brouillon approuvé renvoie le ticket existant avec `duplicate_prevented=True`.

---

## 5. Exécution et Validation

```bash
# 1. Lancer la suite de tests automatisés de bout en bout (L3.6)
.\.venv\Scripts\python.exe test_mcp_workflow.py

# 2. Lancer l'interface Streamlit (onglet "🎫 Maintenance & MCP (Étape 3)")
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

