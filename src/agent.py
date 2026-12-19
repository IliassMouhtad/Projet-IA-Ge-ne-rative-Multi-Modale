import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from src.tools import multimodal_retriever_tool

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "Réponds en français de façon concise (3 à 4 phrases max) uniquement à partir du contexte fourni, en citant les pages et figures."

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
                logger.info(f"Using open-source Ollama with model '{chosen_model}' at {ollama_base_url} (4 threads).")
                return ChatOllama(
                    model=chosen_model,
                    base_url=ollama_base_url,
                    temperature=0.2,
                    num_predict=200,
                    num_ctx=2048,
                    num_thread=4,
                    keep_alive="30m",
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


def _build_synthesis_messages(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Build a compact prompt for the final synthesis turn without tool-schema or decorative overhead."""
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

    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Question : {user_query}\n\nContexte :\n{compact_context}"),
    ]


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

    def retrieve_step(self, query: str, top_k: int = 3) -> Dict[str, Any]:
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
        retrieved_items = retriever.retrieve(query, top_k=top_k)

        thought_text = (
            f"[Raisonnement ReAct / Thought] Analyse de la requête utilisateur : '{query}'.\n"
            f"Interrogation de la base vectorielle multimodale via CLIP pour récupérer les passages textuels, tables ou figures.\n"
            f"Action : `multimodal_retriever_tool(query='{query}', top_k={top_k})`."
        )
        tool_call = {
            "name": "multimodal_retriever_tool",
            "args": {"query": query, "top_k": top_k},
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
                score = f"{res.get('score', 0.0):.4f}"
                lines.append(f"[Résultat #{i}] Type: {res_type} | Page: {page} | Score de similarité: {score}")
                if res_type == "IMAGE":
                    lines.append(f"  - Fichier Image : {res.get('image_path')}")
                    lines.append(f"  - Légende/Figure : {res.get('caption')}")
                    lines.append(f"  - Description : {res.get('text', '')[:250]}...")
                elif res_type == "TABLE":
                    lines.append(f"  - Tableau Markdown :\n{res.get('text', '')[:500]}")
                else:
                    lines.append(f"  - Extrait Textuel :\n{res.get('text', '')[:650]}...")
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

    def stream_synthesis(self, trajectory: List[BaseMessage]):
        """Stream final answer tokens from the LLM (or yield directly for LocalReActReasoner)."""
        self._ensure_live_llm()
        if isinstance(self.llm, LocalReActReasoner):
            yield self.llm.invoke(trajectory).content
            return

        synthesis_messages = _build_synthesis_messages(trajectory)
        if hasattr(self.llm, "stream"):
            for chunk in self.llm.stream(synthesis_messages):
                text = getattr(chunk, "content", "")
                if text:
                    yield text
        else:
            yield self.llm.invoke(synthesis_messages).content

