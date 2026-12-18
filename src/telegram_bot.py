"""
Bot Telegram MAINTiDOC (Étape 4 — L4.1)
Connecté à l'API FastAPI (`src/api.py`) en mode long-polling (aucune IP publique requise).

Commandes prises en charge :
  /start                          - Initialise la session et affiche l'aide
  /whoami                         - Affiche l'ID Telegram, le rôle RBAC et les permissions
  /ask <question>                 - Question RAG multimodale (ou simple message texte libre)
  /reset                          - Réinitialise l'historique de conversation (nouveau chat)
  /history <equipment_id>         - Historique d'un équipement via MCP (ex: /history PUMP-101)
  /tickets <equipment_id>         - Tickets ouverts via MCP (ex: /tickets PUMP-101)
  /create_ticket <id> | <desc>    - Prépare un brouillon de ticket + boutons Approuver / Annuler
  /approve                        - Approuve le brouillon en attente (jeton HMAC)
  /cancel                         - Annule le brouillon en attente
  [Envoyer une photo]             - Recherche visuelle CLIP + synthèse agent (/analyze)
  [Envoyer un fichier .pdf]       - Upload et indexation multimodale dans la base locale
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("telegram_bot")

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


async def _api_get(path: str, params: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(f"{API_BASE_URL}{path}", params=params)
        resp.raise_for_status()
        return resp.json()


async def _api_post(path: str, json_body: Optional[Dict[str, Any]] = None, timeout: float = 120.0) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{API_BASE_URL}{path}", json=json_body)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(detail)
        return resp.json()


async def _resolve_identity(update: Update) -> Optional[Dict[str, Any]]:
    user = update.effective_user
    if user is None:
        return None
    identity = await _api_get(f"/auth/whoami/{user.id}")
    if not identity.get("authorized"):
        msg = update.effective_message
        if msg:
            await msg.reply_text(
                f"⛔ Accès refusé.\nVotre ID Telegram est `{user.id}`.\n"
                f"{identity.get('error', '')}",
                parse_mode="Markdown",
            )
        return None
    return identity


def _session_id(update: Update) -> str:
    chat = update.effective_chat
    return f"tg_{chat.id}" if chat else "tg_default"


async def _send_long_text(update: Update, text: str):
    """Split replies > 4000 chars to respect Telegram message limit."""
    msg = update.effective_message
    if not msg:
        return
    clean = text.strip() or "(Réponse vide)"
    for i in range(0, len(clean), 3900):
        await msg.reply_text(clean[i : i + 3900])


# ------------------------------------------------------------------------------
# Command Handlers
# ------------------------------------------------------------------------------
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    user = update.effective_user
    welcome = (
        f"👋 Bienvenue {user.first_name or ''} sur *MAINTiDOC Bot* !\n\n"
        f"🆔 *Identité active* : `{identity['user_id']}` (rôle : `{identity['role']}`)\n"
        f"🔑 *Votre ID Telegram* : `{user.id}`\n\n"
        "*Fonctionnalités disponibles :*\n"
        "• Posez directement une question en texte libre (ou `/ask <question>`)\n"
        "• Envoyez une *photo* pour une recherche visuelle CLIP\n"
        "• Envoyez un *PDF* pour l'indexer dans la base locale\n"
        "• `/history PUMP-101` — Historique GMAO (MCP)\n"
        "• `/tickets PUMP-101` — Tickets ouverts (MCP)\n"
        "• `/create_ticket PUMP-101 | Fuite palier` — Brouillon + validation humaine\n"
        "• `/approve` ou `/cancel` — Valider/annuler le ticket en attente\n"
        "• `/reset` — Nouvelle conversation (efface la mémoire)\n"
        "• `/whoami` — Voir votre rôle et permissions RBAC"
    )
    await update.effective_message.reply_text(welcome, parse_mode="Markdown")


async def cmd_whoami(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    user = update.effective_user
    perms = ", ".join(identity.get("permissions", [])) or "aucune"
    mode = "Mapping explicite" if identity.get("mapped") else "Mode démo local (non verrouillé)"
    await update.effective_message.reply_text(
        f"🆔 ID Telegram : `{user.id}`\n"
        f"👤 Utilisateur app : `{identity['user_id']}`\n"
        f"🎭 Rôle RBAC : `{identity['role']}`\n"
        f"🔐 Permissions : `{perms}`\n"
        f"⚙️ Mode : {mode}",
        parse_mode="Markdown",
    )


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    await _api_post(f"/reset/{_session_id(update)}")
    await update.effective_message.reply_text("🗑️ Historique de conversation réinitialisé. Nouveau chat prêt !")


async def _handle_question(update: Update, question: str):
    identity = await _resolve_identity(update)
    if not identity:
        return
    await update.effective_chat.send_action(ChatAction.TYPING)
    status_msg = await update.effective_message.reply_text("🔍 Recherche dans les documents techniques...")
    try:
        sources: List[Dict[str, Any]] = []
        images: List[Dict[str, Any]] = []
        buf = ""
        last_edit = 0.0
        last_sent_text = ""

        async with httpx.AsyncClient(timeout=180.0) as client:
            async with client.stream(
                "POST",
                f"{API_BASE_URL}/ask_stream",
                json={
                    "query": question,
                    "session_id": _session_id(update),
                    "top_k": 2,
                    "user_id": identity["user_id"],
                },
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(body.decode("utf-8", errors="replace"))

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    ev = json.loads(line)
                    kind = ev.get("event")
                    if kind == "meta":
                        sources = ev.get("sources", [])
                        images = ev.get("images", [])
                        if sources:
                            src_preview = ", ".join(
                                f"{(s.get('doc_name') or 'doc')[:22]} p.{s['page']}" for s in sources
                            )
                            preview = f"📚 Passages trouvés ({src_preview})\n✍️ Génération en cours..."
                            await status_msg.edit_text(preview)
                            last_sent_text = preview
                            last_edit = time.monotonic()
                    elif kind == "token":
                        buf += ev.get("text", "")
                        now = time.monotonic()
                        # Throttle Telegram message edits (~1.3s) to avoid flood limits while feeling instant
                        if buf.strip() and (now - last_edit) >= 1.3 and len(buf) < 3800:
                            live_text = f"{buf.strip()} ▍"
                            if live_text != last_sent_text:
                                try:
                                    await status_msg.edit_text(live_text)
                                    last_sent_text = live_text
                                    last_edit = now
                                except Exception:
                                    pass
                    elif kind == "done":
                        buf = ev.get("answer", buf)

        src_line = ""
        if sources:
            formatted = ", ".join(
                f"{s.get('doc_name') or s['type']} p.{s['page']} ({s['score']:.2f})" for s in sources
            )
            src_line = f"\n\n📚 Sources : {formatted}"

        final_text = f"{buf.strip() or '(Réponse vide)'}{src_line}"
        if len(final_text) <= 3900:
            if final_text != last_sent_text:
                await status_msg.edit_text(final_text)
        else:
            await status_msg.delete()
            await _send_long_text(update, final_text)

        # Send retrieved figures/images back to the phone!
        for img in images[:2]:
            img_path = Path(img["image_path"])
            if img_path.exists():
                with open(img_path, "rb") as f:
                    await update.effective_message.reply_photo(
                        photo=f,
                        caption=f"Page {img.get('page')} — {img.get('caption') or 'Figure'} (score {img.get('score')})",
                    )
    except Exception as exc:
        try:
            await status_msg.edit_text(f"❌ Erreur lors du traitement : {exc}")
        except Exception:
            await update.effective_message.reply_text(f"❌ Erreur lors du traitement : {exc}")


async def cmd_ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = " ".join(context.args).strip()
    if not query:
        await update.effective_message.reply_text("Usage : `/ask Quelle est la formule de l'attention ?`", parse_mode="Markdown")
        return
    await _handle_question(update, query)


async def handle_free_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.effective_message.text or "").strip()
    if text:
        await _handle_question(update, text)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    await update.effective_chat.send_action(ChatAction.TYPING)
    status_msg = await update.effective_message.reply_text("🖼️ Analyse visuelle CLIP en cours...")
    try:
        photo = update.effective_message.photo[-1]
        tg_file = await photo.get_file()
        caption = (update.effective_message.caption or "").strip()

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        await tg_file.download_to_drive(custom_path=str(tmp_path))

        async with httpx.AsyncClient(timeout=180.0) as client:
            with open(tmp_path, "rb") as f:
                resp = await client.post(
                    f"{API_BASE_URL}/analyze",
                    files={"file": (tmp_path.name, f, "image/jpeg")},
                    data={
                        "question": caption,
                        "session_id": _session_id(update),
                        "top_k": "3",
                        "user_id": identity["user_id"],
                    },
                )
            resp.raise_for_status()
            res = resp.json()

        tmp_path.unlink(missing_ok=True)
        await status_msg.delete()
        await _send_long_text(update, res.get("answer", ""))

        for img in res.get("images", [])[:2]:
            img_path = Path(img["image_path"])
            if img_path.exists():
                with open(img_path, "rb") as f:
                    await update.effective_message.reply_photo(
                        photo=f,
                        caption=f"Correspondance : Page {img.get('page')} — {img.get('caption') or 'Figure'} (score {img.get('score')})",
                    )
    except Exception as exc:
        await status_msg.edit_text(f"❌ Erreur d'analyse d'image : {exc}")


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    doc = update.effective_message.document
    if not doc or not (doc.file_name or "").lower().endswith(".pdf"):
        await update.effective_message.reply_text("ℹ️ Envoyez un fichier `.pdf` pour l'indexer.")
        return

    status_msg = await update.effective_message.reply_text(f"📥 Téléchargement et indexation de `{doc.file_name}`...", parse_mode="Markdown")
    try:
        tg_file = await doc.get_file()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        await tg_file.download_to_drive(custom_path=str(tmp_path))

        async with httpx.AsyncClient(timeout=300.0) as client:
            with open(tmp_path, "rb") as f:
                resp = await client.post(
                    f"{API_BASE_URL}/upload_pdf",
                    files={"file": (doc.file_name, f, "application/pdf")},
                    data={"user_id": identity["user_id"]},
                )
            resp.raise_for_status()
            res = resp.json()

        tmp_path.unlink(missing_ok=True)
        stats = res.get("stats", {})
        await status_msg.edit_text(
            f"✅ Document `{doc.file_name}` indexé !\n"
            f"• Total nœuds : {stats.get('total_nodes', '?')}\n"
            f"• Textes : {stats.get('text_nodes', '?')} | Tableaux : {stats.get('table_nodes', '?')} | Images : {stats.get('image_nodes', '?')}",
            parse_mode="Markdown",
        )
    except Exception as exc:
        await status_msg.edit_text(f"❌ Erreur d'indexation PDF : {exc}")


# ------------------------------------------------------------------------------
# MCP Maintenance Commands (Étape 3/4)
# ------------------------------------------------------------------------------
async def cmd_history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    if not context.args:
        await update.effective_message.reply_text("Usage : `/history PUMP-101` (équipements : `PUMP-101`, `COMP-202`, `CONV-303`, `TURB-404`)", parse_mode="Markdown")
        return
    eq_id = context.args[0].strip().upper()
    await update.effective_chat.send_action(ChatAction.TYPING)
    res = await _api_get(f"/mcp/history/{eq_id}", params={"user_id": identity["user_id"]}, timeout=60.0)
    if res.get("status") != "ok":
        await update.effective_message.reply_text(f"❌ {res.get('error', 'Erreur MCP')}")
        return
    eq = res.get("equipment", {})
    lines = [
        f"📜 Historique MCP — {eq.get('equipment_id')} ({eq.get('name')})",
        f"État : {eq.get('status')} | Lieu : {eq.get('location')}\n",
    ]
    for ev in res.get("history", []):
        lines.append(f"• [{ev['event_date']}] {ev['event_type']} ({ev['technician']}) : {ev['summary']}")
    await _send_long_text(update, "\n".join(lines))


async def cmd_tickets(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    if not context.args:
        await update.effective_message.reply_text("Usage : `/tickets PUMP-101`", parse_mode="Markdown")
        return
    eq_id = context.args[0].strip().upper()
    await update.effective_chat.send_action(ChatAction.TYPING)
    res = await _api_get(f"/mcp/tickets/{eq_id}", params={"user_id": identity["user_id"]}, timeout=60.0)
    if res.get("status") != "ok":
        await update.effective_message.reply_text(f"❌ {res.get('error', 'Erreur MCP')}")
        return
    tickets = res.get("open_tickets", [])
    if not tickets:
        await update.effective_message.reply_text(f"✅ Aucun ticket ouvert actuellement sur {eq_id}.")
        return
    lines = [f"📂 Tickets ouverts MCP — {eq_id} ({len(tickets)}) :\n"]
    for t in tickets:
        lines.append(f"• {t['ticket_id']} : {t['title']}\n  {t['description']}")
    await _send_long_text(update, "\n".join(lines))


async def cmd_create_ticket(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    raw = " ".join(context.args).strip()
    if "|" not in raw:
        await update.effective_message.reply_text(
            "Usage : `/create_ticket PUMP-101 | Fuite garniture et température palier 82°C`",
            parse_mode="Markdown",
        )
        return
    eq_id, issue = [part.strip() for part in raw.split("|", 1)]
    status_msg = await update.effective_message.reply_text("⏳ Consultation MCP & génération du brouillon de ticket...")
    try:
        res = await _api_post(
            "/mcp/draft",
            json_body={
                "equipment_id": eq_id.upper(),
                "issue_description": issue,
                "user_id": identity["user_id"],
                "session_id": _session_id(update),
                "use_llm": False,
            },
            timeout=90.0,
        )
        state = res.get("state", {})
        if not res.get("interrupted"):
            await status_msg.edit_text(f"❌ {state.get('error', 'Impossible de préparer le brouillon.')}")
            return

        draft = state["ticket_draft"]
        thread_id = res["thread_id"]
        warning = f"\n⚠️ {draft['warning_existing_tickets']}\n" if draft.get("warning_existing_tickets") else ""
        text = (
            "📝 BROUILLON DE TICKET (Workflow interrompu — validation humaine requise)\n\n"
            f"Équipement : {draft['equipment_id']} | Priorité : {draft['priority']}\n"
            f"Titre : {draft['title']}\n\n"
            f"{draft['description']}\n"
            f"{warning}\n"
            f"🔑 Idempotence : {draft['idempotency_key']}\n"
            f"🔒 SHA-256 : {draft['content_hash'][:16]}..."
        )
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("✅ Approuver & Créer", callback_data=f"approve:{thread_id}"),
                InlineKeyboardButton("❌ Annuler", callback_data=f"cancel:{thread_id}"),
            ]
        ])
        await status_msg.delete()
        await update.effective_message.reply_text(text, reply_markup=keyboard)
    except Exception as exc:
        await status_msg.edit_text(f"❌ Erreur workflow MCP : {exc}")


async def _do_approve(update: Update, identity: Dict[str, Any], thread_id: Optional[str] = None) -> str:
    res = await _api_post(
        "/mcp/approve",
        json_body={
            "thread_id": thread_id,
            "session_id": _session_id(update),
            "user_id": identity["user_id"],
        },
        timeout=90.0,
    )
    state = res.get("state", {})
    status = state.get("status")
    if status == "created":
        t = state.get("creation_result", {}).get("ticket", {})
        return f"✅ Ticket créé avec succès : {t.get('ticket_id')}\nTitre : {t.get('title')}\nApprouvé par : {t.get('approved_by')}"
    return f"🛑 Création bloquée côté serveur MCP ({status}) : {state.get('error', '')}"


async def _do_cancel(update: Update, identity: Dict[str, Any], thread_id: Optional[str] = None) -> str:
    await _api_post(
        "/mcp/cancel",
        json_body={
            "thread_id": thread_id,
            "session_id": _session_id(update),
            "user_id": identity["user_id"],
            "reason": "Annulé explicitement depuis Telegram.",
        },
        timeout=60.0,
    )
    return "🚫 Création annulée — aucun ticket n'a été créé."


async def cmd_approve(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    try:
        msg = await _do_approve(update, identity)
        await update.effective_message.reply_text(msg)
    except Exception as exc:
        await update.effective_message.reply_text(f"❌ {exc}")


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    identity = await _resolve_identity(update)
    if not identity:
        return
    try:
        msg = await _do_cancel(update, identity)
        await update.effective_message.reply_text(msg)
    except Exception as exc:
        await update.effective_message.reply_text(f"❌ {exc}")


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    identity = await _resolve_identity(update)
    if not identity:
        return
    data = query.data or ""
    try:
        if data.startswith("approve:"):
            tid = data.split(":", 1)[1]
            result_text = await _do_approve(update, identity, thread_id=tid)
        elif data.startswith("cancel:"):
            tid = data.split(":", 1)[1]
            result_text = await _do_cancel(update, identity, thread_id=tid)
        else:
            result_text = "Action inconnue."
        await query.edit_message_reply_markup(reply_markup=None)
        await query.message.reply_text(result_text)
    except Exception as exc:
        await query.message.reply_text(f"❌ {exc}")


def main():
    if not TELEGRAM_BOT_TOKEN:
        logger.error("TELEGRAM_BOT_TOKEN manquant dans .env ! Configurez-le avant de lancer le bot.")
        sys.exit(1)

    logger.info(f"Démarrage du bot Telegram MAINTiDOC (API: {API_BASE_URL})...")
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", cmd_start))
    application.add_handler(CommandHandler("help", cmd_start))
    application.add_handler(CommandHandler("whoami", cmd_whoami))
    application.add_handler(CommandHandler("ask", cmd_ask))
    application.add_handler(CommandHandler("reset", cmd_reset))
    application.add_handler(CommandHandler("history", cmd_history))
    application.add_handler(CommandHandler("tickets", cmd_tickets))
    application.add_handler(CommandHandler("create_ticket", cmd_create_ticket))
    application.add_handler(CommandHandler("approve", cmd_approve))
    application.add_handler(CommandHandler("cancel", cmd_cancel))
    application.add_handler(CallbackQueryHandler(handle_callback))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_free_text))

    logger.info("Bot Telegram en écoute (long-polling)...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()

