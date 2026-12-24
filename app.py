import os
import sys
import tempfile
import shutil
from pathlib import Path
from PIL import Image
import streamlit as st

# Configure wide page layout immediately
st.set_page_config(
    page_title="RAG Multimodal & Agentique",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Lightweight imports only
from src.config import (
    DEFAULT_PDF_PATH,
    OUTPUT_IMAGE_DIR,
    PG_TABLE_NAME,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIM,
    DB_HOST,
    DB_PORT,
    DB_NAME,
    get_available_ollama_models,
    get_active_vector_backend,
)

# Modern UI styling (glassmorphism cards, gradient hero, pill tabs, refined sidebar)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stMarkdown, .stTextInput, .stButton, .stSelectbox {
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }

    /* Page background & spacing */
    .stApp {
        background:
            radial-gradient(1100px 500px at 85% -10%, rgba(99,102,241,0.18), transparent 60%),
            radial-gradient(900px 480px at -10% 10%, rgba(14,165,233,0.14), transparent 55%),
            #0B1020;
    }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px; }
    header[data-testid="stHeader"] { background: transparent; }

    /* Hero header */
    .hero {
        position: relative;
        padding: 28px 32px;
        border-radius: 20px;
        margin-bottom: 1.4rem;
        background: linear-gradient(135deg, rgba(99,102,241,0.30), rgba(14,165,233,0.18) 55%, rgba(16,185,129,0.14));
        border: 1px solid rgba(148,163,184,0.22);
        box-shadow: 0 18px 50px rgba(2,6,23,0.45);
        overflow: hidden;
    }
    .hero::after {
        content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
        background: radial-gradient(circle, rgba(129,140,248,0.45), transparent 65%);
        filter: blur(6px);
    }
    .hero-title {
        font-size: 2.15rem; font-weight: 800; letter-spacing: -0.02em; margin: 0 0 6px 0;
        background: linear-gradient(90deg, #E0E7FF, #93C5FD 45%, #6EE7B7);
        -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-sub { font-size: 1.0rem; color: #B6C0DA; margin-bottom: 14px; max-width: 820px; }
    .badge-row { display: flex; flex-wrap: wrap; gap: 8px; position: relative; z-index: 1; }
    .badge {
        display: inline-flex; align-items: center; gap: 6px;
        font-size: 0.78rem; font-weight: 600; padding: 5px 12px; border-radius: 999px;
        color: #DDE5FF; background: rgba(15,23,42,0.55);
        border: 1px solid rgba(148,163,184,0.30);
        backdrop-filter: blur(6px);
    }
    .badge.ok  { color: #A7F3D0; border-color: rgba(16,185,129,0.55); background: rgba(16,185,129,0.12); }
    .badge.warn{ color: #FDE68A; border-color: rgba(245,158,11,0.55); background: rgba(245,158,11,0.12); }

    /* Tabs as pills */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px; padding: 6px; border-radius: 14px;
        background: rgba(19,26,48,0.75); border: 1px solid rgba(148,163,184,0.15);
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px; padding: 0 18px; border-radius: 10px; font-weight: 600; color: #9AA7C7;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #fff !important;
        background: linear-gradient(135deg, #6366F1, #3B82F6) !important;
        box-shadow: 0 6px 18px rgba(99,102,241,0.40);
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

    /* Section headings */
    h3 { font-weight: 700 !important; letter-spacing: -0.01em; }

    /* Buttons */
    .stButton > button {
        border-radius: 12px; font-weight: 600; padding: 0.55rem 1.1rem;
        border: 1px solid rgba(148,163,184,0.28);
        background: rgba(30,41,75,0.6); color: #E5E9F5;
        transition: all .18s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px); border-color: #818CF8; color: #fff;
        box-shadow: 0 8px 22px rgba(99,102,241,0.28);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366F1, #3B82F6);
        border: none; color: #fff;
        box-shadow: 0 8px 22px rgba(99,102,241,0.38);
    }
    .stButton > button[kind="primary"]:hover { filter: brightness(1.1); }

    /* Inputs */
    .stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div {
        border-radius: 12px !important;
        background: rgba(15,23,42,0.75) !important;
        border: 1px solid rgba(148,163,184,0.25) !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #818CF8 !important; box-shadow: 0 0 0 3px rgba(99,102,241,0.25) !important;
    }
    [data-testid="stFileUploader"] section {
        border-radius: 14px; background: rgba(15,23,42,0.6); border: 1.5px dashed rgba(129,140,248,0.45);
    }

    /* Alerts, expanders, dataframes, images */
    .stAlert { border-radius: 14px; border: 1px solid rgba(148,163,184,0.18); }
    [data-testid="stExpander"] {
        border-radius: 14px; border: 1px solid rgba(148,163,184,0.20);
        background: rgba(19,26,48,0.65);
    }
    [data-testid="stExpander"] summary { font-weight: 600; }
    [data-testid="stImage"] img { border-radius: 14px; border: 1px solid rgba(148,163,184,0.22); }
    [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111830 0%, #0D1226 100%);
        border-right: 1px solid rgba(148,163,184,0.15);
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #C7D2FE; }
    .brand {
        display: flex; align-items: center; gap: 12px; padding: 6px 2px 14px 2px;
    }
    .brand-logo {
        width: 44px; height: 44px; border-radius: 13px; display: grid; place-items: center; font-size: 1.5rem;
        background: linear-gradient(135deg, #6366F1, #0EA5E9);
        box-shadow: 0 8px 20px rgba(99,102,241,0.45);
    }
    .brand-name { font-weight: 800; font-size: 1.05rem; color: #E0E7FF; line-height: 1.1; }
    .brand-tag { font-size: 0.74rem; color: #8FA0C8; }
    .side-label {
        font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: .09em;
        color: #7C8BB3; margin: 6px 0 4px 0;
    }
    .arch-card {
        border-radius: 14px; padding: 12px 14px; font-size: 0.82rem; line-height: 1.7;
        background: rgba(30,41,75,0.45); border: 1px solid rgba(148,163,184,0.18); color: #C3CDE6;
    }
    .arch-card b { color: #E0E7FF; }
    .arch-card code { color: #A5B4FC; background: rgba(99,102,241,0.14); border-radius: 6px; padding: 1px 6px; }

    /* Cards used in tabs */
    .card {
        border-radius: 16px; padding: 16px 18px; margin: 6px 0 14px 0;
        background: rgba(19,26,48,0.75); border: 1px solid rgba(148,163,184,0.18);
        box-shadow: 0 10px 30px rgba(2,6,23,0.30);
    }
    .answer-title { font-size: 1.15rem; font-weight: 700; margin: 8px 0; color: #C7D2FE; }
    .chip-hint { font-size: 0.8rem; color: #8FA0C8; margin: 2px 0 6px 0; }

    /* Hide default footer */
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_cached_agent(provider_name: str):
    """Lazy-load and cache the compiled LangGraph agent, CLIP retriever, and warm up Ollama."""
    from src.agent import MultimodalRAGAgent, warmup_ollama_async
    from src.tools import get_retriever
    if provider_name in ("ollama", "auto"):
        warmup_ollama_async()
    get_retriever()
    return MultimodalRAGAgent(provider=provider_name)


@st.cache_resource
def get_cached_retriever():
    """Lazy-load and cache the multimodal retriever instance."""
    from src.query_engine import MultimodalRetriever
    return MultimodalRetriever(similarity_top_k=4)


@st.cache_resource
def get_cached_mcp_runner():
    """Cache the LangGraph HITL Maintenance + MCP workflow runner (keeps MemorySaver state)."""
    from src.mcp_workflow import MaintenanceWorkflowRunner
    return MaintenanceWorkflowRunner()


@st.cache_resource
def get_cached_v2_pipeline():
    """Cache the Étape 2 Multimodal RAG V2 pipeline (VLM/CLIP + RRF + Cross-Encoder Reranker)."""
    from src.multimodal_rag import MultimodalRAGPipelineV2
    return MultimodalRAGPipelineV2()


# ==============================================================================
# SIDEBAR : Gestion Documentaire & Configuration
# ==============================================================================
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">🤖</div>'
        '<div><div class="brand-name">RAG Multimodal</div>'
        '<div class="brand-tag">Agentique · 100 % local</div></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">1 · Document PDF</div>', unsafe_allow_html=True)
    doc_source = st.radio(
        "Source documentaire :",
        ["Document par défaut (Attention Is All You Need)", "Uploader un nouveau PDF"],
    )

    pdf_to_process = DEFAULT_PDF_PATH

    if doc_source == "Uploader un nouveau PDF":
        uploaded_file = st.file_uploader("Sélectionner un fichier PDF :", type=["pdf"])
        if uploaded_file is not None:
            temp_dir = Path("uploaded_docs")
            temp_dir.mkdir(exist_ok=True)
            saved_pdf_path = temp_dir / uploaded_file.name
            with open(saved_pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            pdf_to_process = saved_pdf_path
            st.success(f"Fichier chargé : {uploaded_file.name}")
    else:
        st.info(f"Fichier actif : `{DEFAULT_PDF_PATH.name}`")

    # Indexation trigger button
    if st.button("🚀 Lancer l'Indexation Multimodale (PGVector)", width="stretch"):
        with st.spinner("Extraction LlamaIndex et vectorisation CLIP en cours..."):
            try:
                from src.indexer import MultimodalIndexer
                indexer = MultimodalIndexer(
                    pdf_path=pdf_to_process,
                    output_image_dir=OUTPUT_IMAGE_DIR,
                    table_name=PG_TABLE_NAME,
                )
                res = indexer.run(force_reindex=True)
                stats = res["stats"]
                st.success("✅ Indexation multimodale réussie !")
                st.json(stats)
                # Clear cached instances
                st.cache_resource.clear()
            except Exception as e:
                st.error(f"Erreur d'indexation : {e}")

    st.divider()

    st.markdown('<div class="side-label">2 · Modèle d\'orchestration (MIND)</div>', unsafe_allow_html=True)
    llm_choice = st.selectbox(
        "Moteur LLM :",
        ["ollama", "auto", "local", "groq", "openai"],
        help="Sélectionnez 'ollama' pour Qwen en local, ou 'local' pour le raisonneur autonome sans clé.",
    )

    # Status check for Ollama / Qwen (instant, no torch needed)
    ollama_models = get_available_ollama_models()
    if ollama_models:
        st.success(f"🟢 Ollama actif : `{ollama_models[0]}`")
    else:
        st.warning("🟠 Ollama éteint ou aucun modèle installé.")

    top_k_val = st.slider("Nombre de résultats (top_k) :", min_value=1, max_value=8, value=2)

    st.divider()
    st.markdown('<div class="side-label">3 · Architecture active</div>', unsafe_allow_html=True)
    backend_label = (
        "SQLite + NumPy (Local, sans Docker)"
        if get_active_vector_backend() == "local"
        else "PostgreSQL + PGVector"
    )
    st.markdown(
        f'<div class="arch-card">'
        f'<b>Embeddings</b> · <code>{EMBEDDING_MODEL_NAME}</code> ({EMBEDDING_DIM}d)<br>'
        f'<b>Vecteurs</b> · <code>{backend_label}</code><br>'
        f'<b>Table</b> · <code>{PG_TABLE_NAME}</code><br>'
        f'<b>Orchestrateur</b> · <code>LangGraph ReAct</code><br>'
        f'<b>Outils</b> · <code>MCP</code>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# MAIN PAGE : Titre et Onglets
# ==============================================================================
_llm_badge = (
    f'<span class="badge ok">● Ollama · {ollama_models[0]}</span>'
    if ollama_models
    else '<span class="badge warn">● Ollama hors ligne</span>'
)
st.markdown(
    f'''
    <div class="hero">
        <div class="hero-title">RAG Multimodal &amp; Agentique</div>
        <div class="hero-sub">Interrogez textes, tableaux et figures d'un document technique grâce à
        l'espace latent CLIP, un agent LangGraph et des outils MCP avec validation humaine.</div>
        <div class="badge-row">
            {_llm_badge}
            <span class="badge">🧠 CLIP ViT-B-32</span>
            <span class="badge">🗄️ {backend_label}</span>
            <span class="badge">🔗 LangGraph ReAct</span>
            <span class="badge">🛡️ MCP · RBAC · HITL</span>
        </div>
    </div>
    ''',
    unsafe_allow_html=True,
)

tab_chat, tab_v2, tab_mcp, tab_gallery, tab_retriever = st.tabs([
    "💬 Chat Agentique (ReAct)",
    "🔬 Multimodal V2 & Reranker (Étape 2)",
    "🎫 Maintenance & MCP (Étape 3)",
    "🖼️ Médias & Tableaux Extraits",
    "🔍 Recherche Vectorielle Directe",
])


# ------------------------------------------------------------------------------
# ONGLET 1 : Chat Agentique (ReAct avec LangGraph + Mémoire Conversationnelle)
# ------------------------------------------------------------------------------
with tab_chat:
    from langchain_core.messages import AIMessage, ToolMessage

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "pending_chat_query" not in st.session_state:
        st.session_state["pending_chat_query"] = None

    def _queue_example(question: str):
        st.session_state["pending_chat_query"] = question

    def _clear_chat():
        st.session_state["chat_messages"] = []
        st.session_state["pending_chat_query"] = None

    def _render_turn_artifacts(msg_data: dict):
        traj = msg_data.get("trajectory") or []
        imgs = msg_data.get("retrieved_items") or []
        if traj:
            with st.expander("🧠 Voir la trajectoire de raisonnement ReAct (LangGraph)", expanded=False):
                for step_i, m in enumerate(traj, start=1):
                    if isinstance(m, AIMessage) and m.tool_calls:
                        st.markdown(f"**Étape {step_i} — 💭 RAISONNEMENT & DÉCISION (MIND) :**")
                        st.info(m.content)
                        for tc in m.tool_calls:
                            st.code(f"Appel d'outil : {tc['name']}\nArguments : {tc['args']}", language="python")
                    elif isinstance(m, ToolMessage):
                        st.markdown(f"**Étape {step_i} — 🔍 OBSERVATION DU CORPS (BODY / Vector Store) :**")
                        st.text_area(
                            "Contenu retourné :",
                            m.content,
                            height=160,
                            disabled=True,
                            key=f"obs_{msg_data.get('id', step_i)}_{step_i}",
                        )
        image_items = [it for it in imgs if it.get("type") == "image"]
        if image_items:
            st.markdown("#### 🖼️ Figures et Diagrammes associés :")
            cols = st.columns(min(len(image_items), 3))
            for idx, img_item in enumerate(image_items):
                p = img_item.get("image_path")
                if p and Path(p).exists():
                    with cols[idx % 3]:
                        st.image(
                            Image.open(p),
                            caption=f"Page {img_item.get('page')} — {img_item.get('caption')}\n(Score: {img_item.get('score'):.4f})",
                            width="stretch",
                        )

    col_hdr1, col_hdr2 = st.columns([4, 1])
    with col_hdr1:
        n_turns = sum(1 for m in st.session_state["chat_messages"] if m["role"] == "user")
        st.markdown(f"### 💬 Conversation avec l'Agent IA" + (f" · `{n_turns}` tour(s)" if n_turns else ""))
    with col_hdr2:
        st.button("🗑️ Nouveau chat", on_click=_clear_chat, width="stretch")

    if not st.session_state["chat_messages"]:
        st.markdown('<div class="chip-hint">Exemples rapides (cliquez pour envoyer) :</div>', unsafe_allow_html=True)
        _ex_cols = st.columns(3)
        _examples = [
            ("📐 Formule d'attention", "Quelle est la formule de l'attention Scaled Dot-Product ?"),
            ("🏗️ Architecture (Fig. 1)", "Describe the Transformer encoder and decoder architecture in Figure 1."),
            ("📊 Scores BLEU", "Quels sont les scores BLEU présentés dans les tableaux ?"),
        ]
        for _col, (_label, _q) in zip(_ex_cols, _examples):
            with _col:
                st.button(_label, key=f"ex_{_label}", on_click=_queue_example, args=(_q,), width="stretch")

    # Optional image query attachment
    with st.expander("📎 Joindre une image (recherche visuelle CLIP)", expanded=False):
        query_image_file = st.file_uploader(
            "Sélectionnez un diagramme ou une figure :",
            type=["png", "jpg", "jpeg"],
            key="query_image_file",
            help="Fournissez un diagramme ou une figure pour une recherche par similarité visuelle CLIP.",
        )
        if query_image_file is not None and st.button("🖼️ Rechercher à partir de cette image", type="primary"):
            temp_img_dir = Path("temp_queries")
            temp_img_dir.mkdir(exist_ok=True)
            img_temp_path = temp_img_dir / query_image_file.name
            with open(img_temp_path, "wb") as f:
                f.write(query_image_file.getbuffer())
            st.session_state["pending_chat_query"] = str(img_temp_path)

    # Display full conversation history
    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
            if msg.get("image_path") and Path(msg["image_path"]).exists():
                st.image(Image.open(msg["image_path"]), caption="Image fournie", width=240)
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_turn_artifacts(msg)

    # Chat input bar (Enter to send)
    typed_prompt = st.chat_input("Posez une question ou poursuivez la conversation...")
    query_to_run = typed_prompt.strip() if typed_prompt and typed_prompt.strip() else st.session_state.pop("pending_chat_query", None)

    if query_to_run:
        is_image_query = Path(query_to_run).exists() and Path(query_to_run).suffix.lower() in {".png", ".jpg", ".jpeg"}
        msg_idx = len(st.session_state["chat_messages"])

        # Snapshot of previous turns (sent to the agent as conversational memory)
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["chat_messages"]
        ]

        user_entry = {
            "id": f"u_{msg_idx}",
            "role": "user",
            "content": "Image envoyée pour recherche visuelle." if is_image_query else query_to_run,
            "image_path": query_to_run if is_image_query else None,
        }
        st.session_state["chat_messages"].append(user_entry)

        with st.chat_message("user", avatar="🧑‍💻"):
            if is_image_query:
                st.image(Image.open(query_to_run), caption="Image fournie", width=240)
            st.markdown(user_entry["content"])

        with st.chat_message("assistant", avatar="🤖"):
            try:
                with st.spinner("Recherche vectorielle multimodale CLIP..."):
                    agent = get_cached_agent(llm_choice)
                    agent._ensure_live_llm()
                    step_data = agent.retrieve_step(
                        query_to_run,
                        top_k=top_k_val,
                        chat_history=prior_history,
                    )

                trajectory = step_data.get("trajectory", [])
                retrieved_items = step_data.get("retrieved_items", [])

                if step_data.get("is_greeting"):
                    full_response = step_data["direct_answer"]
                    st.markdown(full_response)
                    st.session_state["chat_messages"].append({
                        "id": f"a_{msg_idx}",
                        "role": "assistant",
                        "content": full_response,
                        "trajectory": [],
                        "retrieved_items": [],
                    })
                else:
                    full_response = st.write_stream(
                        agent.stream_synthesis(trajectory, chat_history=prior_history)
                    )
                    assistant_entry = {
                        "id": f"a_{msg_idx}",
                        "role": "assistant",
                        "content": str(full_response),
                        "trajectory": trajectory,
                        "retrieved_items": retrieved_items,
                    }
                    _render_turn_artifacts(assistant_entry)
                    st.session_state["chat_messages"].append(assistant_entry)

            except Exception as e:
                err_msg = f"Une erreur est survenue lors de l'exécution de l'agent : {e}"
                st.error(err_msg)
                st.session_state["chat_messages"].append({
                    "id": f"a_{msg_idx}",
                    "role": "assistant",
                    "content": err_msg,
                    "trajectory": [],
                    "retrieved_items": [],
                })


# ------------------------------------------------------------------------------
# ONGLET 2 : Multimodal V2 & Reranker Fine-Tuné (Étape 2 — L2.1 à L2.6)
# ------------------------------------------------------------------------------
with tab_v2:
    import json as _json

    st.markdown("### 🔬 Pipeline Multimodal V2 : Analyse VLM/CLIP, Reranker Fine-Tuné & Sortie Pydantic")
    st.caption(
        "Combine fusion RRF (CLIP + lexical FR/EN), Cross-Encoder multilingue fine-tuné (`models/reranker_v1`), "
        "contrôle qualité photo (netteté/contraste) et sortie structurée `MultimodalRAGResponse`."
    )

    col_v1, col_v2, col_v3 = st.columns([2.2, 1.3, 1.0])
    with col_v1:
        v2_query = st.text_input(
            "Question technique :",
            value="Comment faire la maintenance préventive d'une pompe ?",
            key="v2_query_input",
        )
    with col_v2:
        v2_mode = st.selectbox(
            "Mode de reranking :",
            ["finetuned", "base", "none"],
            format_func=lambda m: {
                "finetuned": "🎯 Reranker adapté (models/reranker_v1)",
                "base": "⚖️ Reranker initial (mmarco-mMiniLMv2)",
                "none": "⚡ Sans reranker (RRF seul)",
            }[m],
            key="v2_reranker_mode",
        )
    with col_v3:
        v2_use_llm = st.checkbox("Synthèse Qwen 2.5", value=True, key="v2_use_llm")

    v2_photo = st.file_uploader(
        "Photographie d'équipement ou schéma (optionnel — contrôle netteté/contraste + VLM/CLIP) :",
        type=["png", "jpg", "jpeg"],
        key="v2_photo_upload",
    )

    if st.button("🚀 Exécuter le Pipeline Multimodal V2", type="primary", key="btn_run_v2"):
        img_arg = None
        if v2_photo is not None:
            tmp_dir = Path("temp_queries")
            tmp_dir.mkdir(exist_ok=True)
            img_path_v2 = tmp_dir / f"v2_{v2_photo.name}"
            img_path_v2.write_bytes(v2_photo.getbuffer())
            img_arg = img_path_v2
            st.image(Image.open(img_path_v2), caption="Image soumise au contrôle qualité & VLM/CLIP", width=260)

        with st.spinner("Exécution RRF → Reranker Cross-Encoder → Sortie structurée Pydantic..."):
            pipe_v2 = get_cached_v2_pipeline()
            resp_v2 = pipe_v2.run(
                query=v2_query,
                image_input=img_arg,
                reranker_mode=v2_mode,
                top_k=max(top_k_val, 3),
                use_llm=v2_use_llm,
            )

        # 1. Métriques de réponse
        m1, m2, m3 = st.columns(3)
        m1.metric("Confiance", f"{resp_v2.confidence_score:.0%}")
        m2.metric("Mode Reranker", resp_v2.reranker_mode)
        m3.metric("Latence totale", f"{resp_v2.latency_ms:.0f} ms")

        # 2. Alerte clarification / incertitudes
        if resp_v2.clarification_needed and resp_v2.clarification_question:
            st.warning(f"❓ **Demande de clarification :** {resp_v2.clarification_question}")
        if resp_v2.uncertainties:
            st.info("⚠️ **Incertitudes signalées :** " + " | ".join(resp_v2.uncertainties))

        # 3. Analyse VLM / Qualité image
        if resp_v2.vlm_analysis is not None:
            va = resp_v2.vlm_analysis
            q = va.quality
            with st.expander(f"📷 Analyse visuelle ({va.backend_used} — {va.model_name})", expanded=True):
                st.markdown(
                    f"**Catégorie détectée :** `{va.detected_category}` (confiance `{va.confidence:.0%}`)  \n"
                    f"**Qualité photo :** `{q.width}×{q.height} px` | Netteté=`{q.sharpness_score}` | "
                    f"Luminosité=`{q.brightness_mean}` | Contraste=`{q.contrast_std}` | Exploitable=`{q.is_acceptable}`"
                )
                st.write(va.description)

        # 4. Réponse synthétisée
        st.markdown('<div class="answer-title">✨ Réponse structurée (MultimodalRAGResponse)</div>', unsafe_allow_html=True)
        st.markdown(resp_v2.answer)

        # 5. Citations vérifiables avant / après reranking
        if resp_v2.citations:
            st.markdown("#### 📚 Citations vérifiables (score avant vs après reranking)")
            cit_rows = [
                {
                    "Document": c.doc_name,
                    "Page": c.page,
                    "Type": c.node_type,
                    "Score RRF (avant)": c.score_before_rerank,
                    "Score Reranker (après)": c.score_after_rerank,
                    "Extrait": c.snippet[:160] + "...",
                }
                for c in resp_v2.citations
            ]
            st.dataframe(cit_rows, use_container_width=True)

        with st.expander("🧾 Voir le JSON Pydantic complet (`MultimodalRAGResponse`)", expanded=False):
            st.json(resp_v2.model_dump())

    # Affichage du rapport comparatif des métriques L2.5 si disponible
    eval_res_path = Path("data/eval_results.json")
    if eval_res_path.exists():
        st.divider()
        st.markdown("#### 📊 Benchmark Comparatif L2.5 (50 requêtes séparées, zéro fuite)")
        eval_data = _json.loads(eval_res_path.read_text(encoding="utf-8"))
        rows_eval = []
        for mode_key, label in [
            ("none", "1. Sans reranker (RRF seul)"),
            ("base", "2. Reranker initial (mmarco-mMiniLMv2)"),
            ("finetuned", "3. Reranker adapté (models/reranker_v1)"),
        ]:
            if mode_key in eval_data.get("modes", {}):
                s = eval_data["modes"][mode_key]
                rows_eval.append({
                    "Configuration": label,
                    "nDCG@5": s["nDCG@5"],
                    "MRR@10": s["MRR@10"],
                    "Recall@5": s["Recall@5"],
                    "Latence moy. (ms)": s["avg_latency_ms"],
                })
        st.dataframe(rows_eval, use_container_width=True)
        tm = eval_data.get("training_metrics")
        if tm:
            st.caption(
                f"Fine-tuning CPU : {tm['trainable_params']/1e6:.2f} M / {tm['total_params']/1e6:.2f} M paramètres "
                f"({tm['trainable_percent']} %) — val_roc_auc : {tm['val_roc_auc_before']:.4f} → {tm['val_roc_auc_after']:.4f} "
                f"en {tm['duration_sec']:.1f} s."
            )


# ------------------------------------------------------------------------------
# ONGLET 3 : Maintenance & MCP (Étape 3 — LangGraph HITL + Serveur/Client MCP)
# ------------------------------------------------------------------------------
with tab_mcp:
    st.markdown("### 🎫 Orchestration Agentique & MCP — Maintenance Contrôlée (Étape 3)")
    st.caption(
        "Workflow LangGraph avec consultation MCP (`get_equipment_history`, `get_open_tickets`), "
        "brouillon structuré, interruption humaine explicite (`interrupt`) et création sécurisée (`create_ticket`) "
        "avec RBAC, jeton HMAC lié au contenu et idempotence."
    )

    from src.mcp_security import USER_ROLES
    from src.mcp_server import MaintenanceDatabase

    col_m1, col_m2, col_m3 = st.columns([1.2, 1.2, 1])
    with col_m1:
        user_options = [f"{uid} ({role})" for uid, role in USER_ROLES.items()]
        selected_user_label = st.selectbox("Identité opérateur (RBAC) :", user_options, index=0)
        selected_user_id = selected_user_label.split(" ")[0]
    with col_m2:
        selected_equipment = st.selectbox(
            "Équipement cible :",
            ["PUMP-101", "COMP-202", "CONV-303", "TURB-404"],
            index=0,
        )
    with col_m3:
        use_ollama_draft = st.checkbox(
            "Rédiger le brouillon via Qwen 2.5 (Ollama)",
            value=False,
            help="Décochez pour un brouillon instantané, cochez pour formuler le texte via Qwen 2.5 local.",
        )

    issue_input = st.text_area(
        "Description de l'anomalie observée :",
        value="Fuite persistante sur la garniture mécanique et hausse de température du palier à 82°C.",
        height=80,
    )

    if st.button("🔍 Consulter MCP & Préparer le Brouillon de Ticket", type="primary"):
        if not issue_input.strip():
            st.warning("Veuillez décrire l'anomalie observée.")
        else:
            with st.spinner("Exécution du workflow LangGraph (check_access → consult_mcp → draft_ticket → interrupt)..."):
                runner = get_cached_mcp_runner()
                run_res = runner.start_workflow(
                    user_id=selected_user_id,
                    equipment_id=selected_equipment,
                    issue_description=issue_input.strip(),
                    use_llm=use_ollama_draft,
                )
                st.session_state["mcp_run"] = run_res
                st.session_state["mcp_last_token"] = None

    mcp_run = st.session_state.get("mcp_run")
    if mcp_run:
        state = mcp_run.get("state", {})
        interrupted = mcp_run.get("interrupted", False)

        # Trace des transitions LangGraph
        with st.expander("🧭 Trace du graphe d'états LangGraph", expanded=True):
            for step_line in state.get("trace", []):
                st.markdown(f"- `{step_line}`")

        # Données MCP consultées
        col_h, col_t = st.columns(2)
        with col_h:
            st.markdown("#### 📜 Historique MCP (`get_equipment_history`)")
            hist_res = state.get("history_result", {})
            if hist_res.get("status") == "ok":
                eq = hist_res.get("equipment", {})
                st.info(f"**{eq.get('equipment_id')}** — {eq.get('name')} | État : `{eq.get('status')}` | {eq.get('location')}")
                for ev in hist_res.get("history", []):
                    st.markdown(f"- **{ev['event_date']}** `{ev['event_type']}` ({ev['technician']}) : {ev['summary']}")
            elif hist_res:
                st.error(hist_res.get("error", "Erreur MCP"))

        with col_t:
            st.markdown("#### 📂 Tickets Ouverts MCP (`get_open_tickets`)")
            tck_res = state.get("open_tickets_result", {})
            if tck_res.get("status") == "ok":
                open_list = tck_res.get("open_tickets", [])
                if open_list:
                    for tk in open_list:
                        st.warning(f"**{tk['ticket_id']}** : {tk['title']}\n\n_{tk['description']}_")
                else:
                    st.success("Aucun ticket ouvert actuellement sur cet équipement.")
            elif tck_res:
                st.error(tck_res.get("error", "Erreur MCP"))

        # Brouillon de ticket & interruption HITL
        draft = state.get("ticket_draft")
        if draft:
            st.divider()
            st.markdown("#### 📝 Brouillon de Ticket Généré (Pydantic `TicketDraft`)")
            if draft.get("warning_existing_tickets"):
                st.warning(draft["warning_existing_tickets"])

            st.markdown(f"**Titre :** `{draft['title']}`  \n**Priorité :** `{draft['priority']}` | **Clé d'idempotence :** `{draft['idempotency_key']}` | **SHA-256 :** `{draft['content_hash'][:16]}...`")
            st.text_area("Description exacte soumise à approbation :", draft["description"], height=125, disabled=True)

            if interrupted:
                st.warning(
                    "⏸️ **Workflow interrompu (`LangGraph interrupt`)** : aucun ticket n'a encore été créé. "
                    "Une approbation humaine explicite est requise."
                )
                col_a1, col_a2 = st.columns(2)
                with col_a1:
                    if st.button("✅ Approuver ce contenu exact et créer le ticket via MCP", type="primary"):
                        runner = get_cached_mcp_runner()
                        resumed = runner.approve_and_resume(
                            thread_id=mcp_run["thread_id"],
                            approving_user_id=selected_user_id,
                        )
                        st.session_state["mcp_run"] = resumed
                        st.session_state["mcp_last_token"] = resumed.get("approval_token")
                        st.rerun()
                with col_a2:
                    if st.button("❌ Annuler la création du ticket"):
                        runner = get_cached_mcp_runner()
                        resumed = runner.reject_and_resume(
                            thread_id=mcp_run["thread_id"],
                            rejecting_user_id=selected_user_id,
                        )
                        st.session_state["mcp_run"] = resumed
                        st.rerun()
            else:
                creation_res = state.get("creation_result", {})
                final_status = state.get("status")
                if final_status == "created":
                    st.success(creation_res.get("message", "Ticket créé avec succès."))
                    st.json(creation_res.get("ticket", {}))
                    if st.session_state.get("mcp_last_token"):
                        if st.button("🔁 Tester l'idempotence (renvoyer exactement la même création MCP)"):
                            runner = get_cached_mcp_runner()
                            dup_res = runner.mcp_client.create_ticket(
                                equipment_id=draft["equipment_id"],
                                title=draft["title"],
                                description=draft["description"],
                                approval_token=st.session_state["mcp_last_token"],
                                user_id=selected_user_id,
                            )
                            st.info(f"Réponse serveur MCP (idempotence) : {dup_res.get('message')}")
                            st.json(dup_res)
                elif final_status == "cancelled":
                    st.info("🚫 Workflow annulé par l'opérateur : aucun ticket n'a été créé.")
                elif final_status in ("denied", "rejected", "error"):
                    st.error(f"🛑 Action bloquée côté serveur MCP ({final_status}) : {state.get('error')}")

    with st.expander("🛡️ Journal d'audit serveur MCP (10 dernières actions)", expanded=False):
        audit_rows = MaintenanceDatabase().get_recent_audit_logs(limit=10)
        if audit_rows:
            st.dataframe(audit_rows, use_container_width=True)
        else:
            st.info("Aucune action journalisée pour le moment.")


# ------------------------------------------------------------------------------
# ONGLET 3 : Galerie des Médias & Tableaux Extraits
# ------------------------------------------------------------------------------
with tab_gallery:
    st.markdown("### Médias, Schémas et Tableaux extraits du document")
    
    img_dir = Path(OUTPUT_IMAGE_DIR)
    if img_dir.exists():
        img_files = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg"))
        if img_files:
            st.markdown(f"**Total images/figures détectées sur disque : {len(img_files)}**")
            cols = st.columns(2)
            for idx, img_path in enumerate(img_files):
                col = cols[idx % 2]
                with col:
                    st.image(Image.open(img_path), caption=img_path.name, width="stretch")
        else:
            st.info("Aucune image trouvée dans le dossier extracted_images/. Lancez l'indexation.")
    else:
        st.info("Le dossier des images n'existe pas encore. Lancez l'indexation.")


# ------------------------------------------------------------------------------
# ONGLET 3 : Recherche Vectorielle Directe (Sans LLM)
# ------------------------------------------------------------------------------
with tab_retriever:
    st.markdown("### Test direct de similarité cosinus (CLIP + PGVector)")
    direct_query = st.text_input("Recherche brute :", value="Figure 1: The Transformer model architecture")
    
    if st.button("Lancer la recherche vectorielle"):
        with st.spinner("Calcul des similarités cosinus..."):
            retriever = get_cached_retriever()
            results = retriever.retrieve(direct_query, top_k=top_k_val)

            for i, r in enumerate(results, start=1):
                st.markdown(f"**[Résultat #{i}] Type: `{r['type'].upper()}` | Page: `{r['page']}` | Similarité Cosinus: `{r['score']:.4f}`**")
                if r["type"] == "image":
                    p = r.get("image_path")
                    if p and Path(p).exists():
                        st.image(Image.open(p), width=300, caption=r.get("caption"))
                st.code(r["text"][:300] + ("..." if len(r["text"]) > 300 else ""), language="markdown")
                st.divider()
