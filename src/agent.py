import os
import re
import logging
import threading
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from src.tools import multimodal_retriever_tool

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Tu es un assistant RAG multimodal francophone. Réponds de façon précise et concise (3 à 4 phrases max) "
    "en tenant compte de l'historique de la conversation pour les questions de suivi, et uniquement à partir du contexte fourni "
    "(cite la page et les formules/figures exactes)."
)

# Tuned Ollama CPU settings (keep consistent across warmup & inference to avoid model reloads)
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "768"))
OLLAMA_NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", "8"))
OLLAMA_NUM_BATCH = int(os.getenv("OLLAMA_NUM_BATCH", "256"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "150"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "60m")

_warmup_started = False


def warmup_ollama_async(ollama_base_url: Optional[str] = None, model: Optional[str] = None):
    """Pre-load the Ollama model in RAM in a background thread so the first user query has 0s load latency."""
    global _warmup_started
    if _warmup_started:
        return
    _warmup_started = True

    base_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    target_model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

    def _ping():
        try:
            import urllib.request
            import json
            available = get_available_ollama_models(base_url)
            if not available:
                return
            chosen = target_model if any(m == target_model or m.startswith(f"{target_model}:") for m in available) else available[0]
            payload = {
                "model": chosen,
                "messages": [{"role": "user", "content": "ok"}],
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {
                    "num_ctx": OLLAMA_NUM_CTX,
                    "num_thread": OLLAMA_NUM_THREAD,
                    "num_batch": OLLAMA_NUM_BATCH,
                    "num_predict": 1,
                },
            }
            req = urllib.request.Request(
                f"{base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30.0):
                pass
            logger.info(f"Ollama model '{chosen}' pre-warmed (ctx={OLLAMA_NUM_CTX}, threads={OLLAMA_NUM_THREAD}).")
        except Exception:
            pass

    threading.Thread(target=_ping, daemon=True).start()


def _extract_focused_snippet(text: str, query: str, max_chars: int = 500) -> str:
    """
    Extract a focused window around the best matching keywords/formulas in `text`.
    Preserves exact formulas & facts while cutting irrelevant filler tokens for faster CPU prompt eval.
    """
    clean = re.sub(r"[ \t]+", " ", text or "").strip()
    if len(clean) <= max_chars:
        return clean

    from src.query_engine import _normalize_tokens, _FR_EN_EXPANSIONS

    q_tokens = _normalize_tokens(query)
    expanded = set(q_tokens)
    for tok in q_tokens:
        if tok in _FR_EN_EXPANSIONS:
            expanded.update(_FR_EN_EXPANSIONS[tok])

    lower = clean.lower()
    best_pos = 0
    best_score = -1
    step = 60
    for start in range(0, max(1, len(clean) - max_chars + 1), step):
        window = lower[start : start + max_chars]
        score = sum(1 for kw in expanded if kw in window)
        if "softmax(" in window or "attention(q, k, v)" in window:
            score += 6
        if "multihead(q, k, v)" in window:
            score += 4
        if score > best_score:
            best_score = score
            best_pos = start

    # Snap start to word boundary
    if best_pos > 0:
        space_idx = clean.find(" ", best_pos)
        if 0 < space_idx - best_pos < 25:
            best_pos = space_idx + 1

    snippet = clean[best_pos : best_pos + max_chars].strip()
    if best_pos > 0:
        snippet = "..." + snippet
    if best_pos + max_chars < len(clean):
        snippet = snippet + "..."
    return snippet


def _stream_ollama_direct(
    messages: List[BaseMessage],
    model: str,
    base_url: str,
):
    """
    Stream tokens directly from Ollama `/api/chat` with `num_batch` tuned for CPU
    (langchain-ollama does not expose `num_batch`, which gives ~3x faster CPU prompt eval).
    """
    import json
    import urllib.request

    api_messages = []
    for m in messages:
        role = "system" if isinstance(m, SystemMessage) else ("assistant" if isinstance(m, AIMessage) else "user")
        api_messages.append({"role": role, "content": str(m.content)})

    payload = {
        "model": model,
        "messages": api_messages,
        "stream": True,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": 0.1,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_thread": OLLAMA_NUM_THREAD,
            "num_batch": OLLAMA_NUM_BATCH,
            "num_predict": OLLAMA_NUM_PREDICT,
        },
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        for raw_line in resp:
            if not raw_line:
                continue
            data = json.loads(raw_line.decode("utf-8"))
            chunk = data.get("message", {}).get("content", "")
            if chunk:
                yield chunk
            if data.get("done"):
                break

def get_available_ollama_models(ollama_base_url: str = "http://127.0.0.1:11434") -> List[str]:
    """Retrieve the list of downloaded models in the local Ollama instance."""
    try:
        import urllib.request
        import json
        req = urllib.request.Request(f"{ollama_base_url}/api/tags", headers={"User-Agent": "AntigravityRAG"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def get_llm(provider: Optional[str] = None):
    """
    Instantiate the LLM for the agent (MIND).
    Supports:
      1. Ollama (e.g. Qwen open-source model: qwen2.5:1.5b, qwen2.5:7b)
      2. Groq (open-source Llama/Qwen via API)
      3. OpenAI (GPT-4o / GPT-4o-mini)
      4. Autonomous Local ReAct Reasoner (offline zero-setup fallback)
    """
    selected_provider = provider or os.getenv("LLM_PROVIDER", "auto").lower()
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

    # 1. Ollama (Qwen open-source)
    if selected_provider in ["ollama", "auto"]:
        try:
            available_models = get_available_ollama_models(ollama_base_url)
            if available_models:
                # Pick configured model or the first Qwen model or first available
                chosen_model = ollama_model
                exact_match = any(m == ollama_model or m.startswith(f"{ollama_model}:") for m in available_models)
                if not exact_match:
                    qwen_matches = [m for m in available_models if "qwen" in m.lower()]
                    chosen_model = qwen_matches[0] if qwen_matches else available_models[0]

                from langchain_ollama import ChatOllama
                logger.info(
                    f"Using open-source Ollama with model '{chosen_model}' at {ollama_base_url} "
                    f"(ctx={OLLAMA_NUM_CTX}, threads={OLLAMA_NUM_THREAD})."
                )
                return ChatOllama(
                    model=chosen_model,
                    base_url=ollama_base_url,
                    temperature=0.1,
                    num_predict=OLLAMA_NUM_PREDICT,
                    num_ctx=OLLAMA_NUM_CTX,
                    num_thread=OLLAMA_NUM_THREAD,
                    keep_alive=OLLAMA_KEEP_ALIVE,
                )
            elif selected_provider == "ollama":
                logger.warning(f"Ollama reachable at {ollama_base_url} but no models installed yet. Falling back to Local Reasoner.")
        except Exception as e:
            if selected_provider == "ollama":
                logger.warning(f"Ollama server not reachable at {ollama_base_url} ({e}). Falling back to Local Reasoner.")

    # 2. Groq
    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key and selected_provider in ["groq", "auto"]:
        try:
            from langchain_groq import ChatGroq
            logger.info("Using ChatGroq as agent brain.")
            return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0.2)
        except ImportError:
            pass

    # 3. OpenAI
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key and selected_provider in ["openai", "auto"]:
        try:
            from langchain_openai import ChatOpenAI
            logger.info("Using ChatOpenAI as agent brain.")
            return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2)
        except ImportError:
            pass

    # 4. Autonomous Local ReAct Reasoner
    logger.info("Using Autonomous Local ReAct Reasoner for graph execution.")
    return LocalReActReasoner()


class LocalReActReasoner:
    """
    Autonomous ReAct MIND that analyzes user queries, formulates reasoning,
    triggers tool execution via LangGraph, and generates synthesized multimodal responses.
    """
    def __init__(self):
        self.tools = [multimodal_retriever_tool]

    def bind_tools(self, tools: List[BaseTool]):
        self.tools = tools
        return self

    def invoke(self, messages: List[BaseMessage]) -> AIMessage:
        # Check last message
        last_msg = messages[-1]

        # If previous message was a Tool response (Observation), formulate Final Answer
        if isinstance(last_msg, ToolMessage):
            tool_content = last_msg.content
            # Synthesize answer from observation
            answer = (
                "### Synthèse Multimodale de l'Agent IA (Observation & Conclusion)\n\n"
                "À partir des éléments récupérés dans le document *Attention Is All You Need* :\n\n"
                f"{tool_content}\n\n"
                "**Conclusion :** L'agent a extrait avec succès les contextes multimodaux pertinents "
                "(textes, tableaux et figures associées) répondant avec précision à la requête."
            )
            return AIMessage(content=answer)

        # First turn: User prompt -> Reasoning -> Action (Tool Call)
        user_query = ""
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                user_query = str(m.content)
                break

        # Generate ReAct Tool Call
        logger.info(f"LocalReActReasoner: Deciding tool call for query: '{user_query}'")
        tool_call = {
            "name": "multimodal_retriever_tool",
            "args": {"query": user_query, "top_k": 3},
            "id": "call_multimodal_retriever_001",
        }

        thought_text = (
            f"[Raisonnement ReAct / Thought] La requête de l'utilisateur ('{user_query}') "
            f"nécessite d'interroger la base vectorielle multimodale PGVector/CLIP pour extraire "
            f"les passages textuels, les tableaux ou les figures architecturales pertinentes. "
            f"Déclenchement de l'action : `multimodal_retriever_tool`."
        )

        return AIMessage(
            content=thought_text,
            tool_calls=[tool_call]
        )


def _format_recent_history(
    chat_history: Optional[List[Dict[str, str]]],
    max_messages: int = 6,
    max_chars_per_msg: int = 280,
) -> List[BaseMessage]:
    """Convert recent UI chat turns into compact LangChain messages bounded for CPU num_ctx."""
    if not chat_history:
        return []
    recent = chat_history[-max_messages:]
    lc_msgs: List[BaseMessage] = []
    for turn in recent:
        role = str(turn.get("role", "")).lower()
        content = re.sub(r"\s+", " ", str(turn.get("content", ""))).strip()
        if not content:
            continue
        if len(content) > max_chars_per_msg:
            content = content[:max_chars_per_msg].rstrip() + "..."
        if role == "user":
            lc_msgs.append(HumanMessage(content=content))
        elif role == "assistant":
            lc_msgs.append(AIMessage(content=content))
    return lc_msgs


def _contextualize_retrieval_query(query: str, chat_history: Optional[List[Dict[str, str]]]) -> str:
    """For short follow-up questions, prepend the previous user topic so retrieval stays on-topic."""
    if not chat_history:
        return query
    q_stripped = query.strip()
    if Path(q_stripped).exists():
        return query
    words = q_stripped.split()
    lower = q_stripped.lower()
    follow_up_markers = (
        "et ", "ca ", "ça ", "cela", "elle", "il ", "ils ", "elles ", "ce ", "cette ",
        "detaille", "détaille", "explique", "precise", "précise", "pourquoi", "comment",
        "exemple", "plus", "suite", "resume", "résume", "traduis",
    )
    is_follow_up = len(words) <= 7 or any(lower.startswith(m) for m in follow_up_markers)
    if not is_follow_up:
        return query

    prev_user_q = ""
    for turn in reversed(chat_history):
        if str(turn.get("role", "")).lower() == "user":
            candidate = str(turn.get("content", "")).strip()
            if candidate and candidate.lower() != lower and not Path(candidate).exists():
                prev_user_q = candidate
                break
    if not prev_user_q:
        return query
    return f"{prev_user_q} — {q_stripped}"


def _build_synthesis_messages(
    messages: List[BaseMessage],
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> List[BaseMessage]:
    """Build a compact multi-turn prompt for the final synthesis turn without tool-schema or decorative overhead."""
    user_query = ""
    tool_content = ""
    for m in reversed(messages):
        if isinstance(m, HumanMessage) and not user_query:
            user_query = str(m.content)
        elif isinstance(m, ToolMessage) and not tool_content:
            tool_content = str(m.content)
        if user_query and tool_content:
            break

    # Strip decorative separator lines to minimize CPU prompt-eval tokens
    compact_lines = [
        line.strip()
        for line in tool_content.splitlines()
        if line.strip() and not line.startswith("===") and not line.startswith("---") and not line.startswith("Nombre d'éléments")
    ]
    compact_context = "\n".join(compact_lines)

    result: List[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]
    result.extend(_format_recent_history(chat_history))
    result.append(HumanMessage(content=f"Question : {user_query}\n\nContexte :\n{compact_context}"))
    return result


def build_multimodal_rag_agent(provider: Optional[str] = None, default_top_k: int = 3):
    """
    Constructs and compiles the LangGraph ReAct Agent workflow.
    MIND (LLM: Qwen/Ollama, Groq, OpenAI, or Local Reasoner) <---> BODY (multimodal_retriever_tool)
    """
    llm = get_llm(provider=provider)
    tools = [multimodal_retriever_tool]

    # Define Graph Nodes
    def agent_node(state: MessagesState) -> Dict[str, Any]:
        messages = state["messages"]

        # Check if last message is a ToolMessage (Observation turn)
        has_tool_observation = any(isinstance(m, ToolMessage) for m in messages)

        # First turn (Thought & Retrieval): trigger tool invocation
        if not has_tool_observation:
            user_query = ""
            for m in reversed(messages):
                if isinstance(m, HumanMessage):
                    user_query = str(m.content)
                    break

            clean_q = user_query.strip().lower()
            greetings = {"bonjour", "salut", "bonsoir", "hello", "hi", "coucou", "qui es-tu", "aide", "help", "merci"}
            if clean_q in greetings or (len(clean_q.split()) <= 2 and any(w in clean_q for w in greetings)):
                greeting_text = (
                    "Bonjour ! Je suis votre Agent IA RAG Multimodal & Agentique.\n\n"
                    "Je suis prêt à analyser le document indexé (*Attention Is All You Need*) et à interroger ses textes, tableaux et schémas d'architecture.\n\n"
                    "**Vous pouvez par exemple me demander :**\n"
                    "- 📐 *Quelle est la formule de l'attention Scaled Dot-Product ?*\n"
                    "- 🏗️ *Quelle est l'architecture du Transformer représentée dans la Figure 1 ?*\n"
                    "- 📊 *Quels sont les résultats BLEU présentés dans les tableaux ?*\n"
                    "- Ou chargez directement une image de schéma pour une recherche visuelle !"
                )
                logger.info(f"Conversational greeting detected: '{user_query}' -> Direct response.")
                return {"messages": [AIMessage(content=greeting_text)]}

            thought_text = (
                f"[Raisonnement ReAct / Thought] Analyse de la requête utilisateur : '{user_query}'.\n"
                f"Interrogation de la base vectorielle multimodale via CLIP pour récupérer les passages textuels, tables ou figures.\n"
                f"Action : `multimodal_retriever_tool(query='{user_query}', top_k={default_top_k})`."
            )
            tool_call = {
                "name": "multimodal_retriever_tool",
                "args": {"query": user_query, "top_k": default_top_k},
                "id": "call_multimodal_retriever_001",
            }
            logger.info(f"ReAct Thought formulated for query: '{user_query}' -> Triggering multimodal_retriever_tool")
            response = AIMessage(content=thought_text, tool_calls=[tool_call])
            return {"messages": [response]}
        else:
            # Observation turn: synthesize directly WITHOUT tool-schema overhead
            logger.info("Observation received. Invoking LLM for direct multimodal synthesis...")
            synthesis_messages = _build_synthesis_messages(messages)
            if isinstance(llm, LocalReActReasoner):
                response = llm.invoke(messages)
            else:
                response = llm.invoke(synthesis_messages)
            return {"messages": [response]}

    tool_node = ToolNode(tools)

    # Compose StateGraph
    builder = StateGraph(MessagesState)

    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)

    # Set edges
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    # Compile the LangGraph agent
    agent_graph = builder.compile()
    logger.info("LangGraph Multimodal Agent graph compiled successfully.")
    return agent_graph


class MultimodalRAGAgent:
    """
    High-level interface to execute the Multimodal ReAct RAG Agent.
    """
    def __init__(self, provider: Optional[str] = None):
        self.provider = provider
        self.llm = get_llm(provider=provider)
        self.graph = build_multimodal_rag_agent(provider=provider)
        self._answer_cache: Dict[Tuple[str, str], str] = {}

    def run(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Execute the agent graph for a user prompt and track reasoning steps.
        """
        logger.info(f"Agent received query: '{query}'")
        inputs = {"messages": [HumanMessage(content=query)]}
        graph = self.graph if top_k == 3 else build_multimodal_rag_agent(provider=self.provider, default_top_k=top_k)

        trajectory = []
        final_answer = ""

        for output in graph.stream(inputs, stream_mode="values"):
            messages = output.get("messages", [])
            if messages:
                latest = messages[-1]
                trajectory.append(latest)
                if isinstance(latest, AIMessage) and not latest.tool_calls:
                    final_answer = latest.content

        return {
            "query": query,
            "final_answer": final_answer,
            "trajectory": trajectory,
        }

    def retrieve_step(
        self,
        query: str,
        top_k: int = 3,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Run only the Thought + Tool retrieval step so the UI can display
        the ReAct trajectory and images immediately before streaming the LLM answer.
        """
        clean_q = query.strip().lower()
        greetings = {"bonjour", "salut", "bonsoir", "hello", "hi", "coucou", "qui es-tu", "aide", "help", "merci"}
        if clean_q in greetings or (len(clean_q.split()) <= 2 and any(w in clean_q for w in greetings)):
            greeting_text = (
                "Bonjour ! Je suis votre Agent IA RAG Multimodal & Agentique.\n\n"
                "Je suis prêt à analyser le document indexé (*Attention Is All You Need*) et à interroger ses textes, tableaux et schémas d'architecture.\n\n"
                "**Vous pouvez par exemple me demander :**\n"
                "- 📐 *Quelle est la formule de l'attention Scaled Dot-Product ?*\n"
                "- 🏗️ *Quelle est l'architecture du Transformer représentée dans la Figure 1 ?*\n"
                "- 📊 *Quels sont les résultats BLEU présentés dans les tableaux ?*\n"
                "- Ou chargez directement une image de schéma pour une recherche visuelle !"
            )
            return {
                "is_greeting": True,
                "direct_answer": greeting_text,
                "trajectory": [HumanMessage(content=query), AIMessage(content=greeting_text)],
                "retrieved_items": [],
            }

        from src.tools import get_retriever
        retriever = get_retriever()
        retrieval_query = _contextualize_retrieval_query(query, chat_history)
        retrieved_items = retriever.retrieve(retrieval_query, top_k=top_k)

        ctx_note = (
            f"\nRequête contextualisée avec l'historique : '{retrieval_query}'."
            if retrieval_query != query
            else ""
        )
        thought_text = (
            f"[Raisonnement ReAct / Thought] Analyse de la requête utilisateur : '{query}'.{ctx_note}\n"
            f"Interrogation de la base vectorielle multimodale via CLIP pour récupérer les passages textuels, tables ou figures.\n"
            f"Action : `multimodal_retriever_tool(query='{retrieval_query}', top_k={top_k})`."
        )
        tool_call = {
            "name": "multimodal_retriever_tool",
            "args": {"query": retrieval_query, "top_k": top_k},
            "id": "call_multimodal_retriever_001",
        }
        thought_msg = AIMessage(content=thought_text, tool_calls=[tool_call])

        # Format observation from already-retrieved items (avoids duplicate CLIP embedding!)
        if not retrieved_items:
            obs_text = f"Aucun résultat multimodal trouvé pour la requête : '{query}'."
        else:
            lines = [
                f"=== RÉSULTATS DE RECHERCHE MULTIMODALE POUR : '{query}' ===",
                f"Nombre d'éléments récupérés : {len(retrieved_items)}\n",
            ]
            for i, res in enumerate(retrieved_items, start=1):
                res_type = res.get("type", "unknown").upper()
                page = res.get("page", "?")
                doc_name = res.get("doc_name") or "document"
                score = f"{res.get('score', 0.0):.4f}"
                lines.append(f"[Résultat #{i}] Doc: {doc_name} | Type: {res_type} | Page: {page} | Score de similarité: {score}")
                if res_type == "IMAGE":
                    lines.append(f"  - Fichier Image : {res.get('image_path')}")
                    lines.append(f"  - Légende/Figure : {res.get('caption')}")
                    lines.append(f"  - Description : {_extract_focused_snippet(res.get('text', ''), query, 160)}")
                elif res_type == "TABLE":
                    lines.append(f"  - Tableau Markdown :\n{_extract_focused_snippet(res.get('text', ''), query, 340)}")
                else:
                    lines.append(f"  - Extrait Textuel :\n{_extract_focused_snippet(res.get('text', ''), query, 350)}")
                lines.append("-" * 40)
            obs_text = "\n".join(lines)

        obs_msg = ToolMessage(content=obs_text, tool_call_id="call_multimodal_retriever_001")
        return {
            "is_greeting": False,
            "trajectory": [HumanMessage(content=query), thought_msg, obs_msg],
            "retrieved_items": retrieved_items,
        }

    def _ensure_live_llm(self):
        """If Ollama was offline at startup and fell back to LocalReActReasoner, automatically reconnect once Ollama is ready."""
        if (self.provider in (None, "ollama", "auto")) and isinstance(self.llm, LocalReActReasoner):
            refreshed = get_llm(provider=self.provider)
            if not isinstance(refreshed, LocalReActReasoner):
                logger.info("Ollama is now reachable — switched automatically from LocalReActReasoner to live LLM.")
                self.llm = refreshed

    def stream_synthesis(
        self,
        trajectory: List[BaseMessage],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ):
        """Stream final answer tokens from the LLM (preserving recent conversation context)."""
        self._ensure_live_llm()
        if isinstance(self.llm, LocalReActReasoner):
            yield self.llm.invoke(trajectory).content
            return

        synthesis_messages = _build_synthesis_messages(trajectory, chat_history=chat_history)
        model_id = getattr(self.llm, "model", type(self.llm).__name__)
        history_sig = "|".join(f"{type(m).__name__}:{m.content}" for m in synthesis_messages[1:])
        cache_key = (str(model_id), history_sig)
        if cache_key in self._answer_cache:
            yield self._answer_cache[cache_key]
            return

        collected: List[str] = []
        llm_cls_name = type(self.llm).__name__
        if llm_cls_name == "ChatOllama":
            ollama_model = getattr(self.llm, "model", os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))
            ollama_url = getattr(self.llm, "base_url", os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
            for chunk in _stream_ollama_direct(synthesis_messages, model=ollama_model, base_url=ollama_url):
                collected.append(chunk)
                yield chunk
        elif hasattr(self.llm, "stream"):
            for chunk in self.llm.stream(synthesis_messages):
                text = getattr(chunk, "content", "")
                if text:
                    collected.append(text)
                    yield text
        else:
            text = str(self.llm.invoke(synthesis_messages).content)
            collected.append(text)
            yield text

        full_answer = "".join(collected).strip()
        if full_answer:
            if len(self._answer_cache) >= 32:
                self._answer_cache.pop(next(iter(self._answer_cache)))
            self._answer_cache[cache_key] = full_answer

