"""
Pipeline RAG Multimodal V2 + Fusion RRF + Reranker Cross-Encoder + Sorties Structurées Pydantic
Étape 2 (L2.2 & L2.6) :
  1. Si une image est fournie -> Analyse VLM / CLIP + contrôle qualité (`VLMImageAnalyzer`).
     En cas d'image floue/sombre/hors sujet -> refuse de deviner et renvoie une demande de clarification.
  2. Recherche hybride avec fusion RRF (Reciprocal Rank Fusion) :
     - Dense sémantique (CLIP 512d)
     - Lexicale bilingue FR/EN (BM25-like overlap)
  3. Reranking Cross-Encoder configurable :
     - `none`      : fusion RRF seule (sans reranker)
     - `base`      : Cross-Encoder initial (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`)
     - `finetuned` : Cross-Encoder adapté localement (`models/reranker_v1`)
  4. Retourne un objet Pydantic `MultimodalRAGResponse` avec citations vérifiables (scores avant/après),
     score de confiance, incertitudes et demande de clarification si confiance faible.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.query_engine import MultimodalRetriever, _FR_EN_EXPANSIONS, _normalize_tokens
from src.schemas import MultimodalRAGResponse, SourceCitation, VLMAnalysisResult
from src.storage import get_local_vector_store
from src.vlm_analyzer import VLMImageAnalyzer

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_RERANKER_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
FINETUNED_RERANKER_DIR = _PROJECT_ROOT / "models" / "reranker_v1"

RerankerMode = Literal["none", "base", "finetuned"]


class CrossEncoderReranker:
    """Lazy-cached Cross-Encoder wrapper supporting both base and fine-tuned checkpoints."""

    _instances: Dict[str, "CrossEncoderReranker"] = {}

    def __init__(self, model_name_or_path: str):
        self.model_name_or_path = model_name_or_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Chargement du reranker Cross-Encoder '{model_name_or_path}' sur {self.device}...")
        local_only = Path(model_name_or_path).exists()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, local_files_only=local_only
        ).to(self.device)
        self.model.eval()

    @classmethod
    def get_instance(cls, mode: RerankerMode) -> Optional["CrossEncoderReranker"]:
        if mode == "none":
            return None
        target = str(FINETUNED_RERANKER_DIR) if mode == "finetuned" else BASE_RERANKER_NAME
        if mode == "finetuned" and not FINETUNED_RERANKER_DIR.exists():
            logger.warning("Modèle fine-tuné models/reranker_v1 introuvable, fallback sur le reranker initial.")
            target = BASE_RERANKER_NAME
        if target not in cls._instances:
            cls._instances[target] = cls(target)
        return cls._instances[target]

    @torch.inference_mode()
    def score_pairs(self, query: str, passages: List[str], max_length: int = 192) -> List[float]:
        if not passages:
            return []
        enc = self.tokenizer(
            [query] * len(passages),
            passages,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**enc).logits.squeeze(-1).detach().cpu().numpy()
        if logits.ndim == 0:
            logits = np.array([float(logits)])
        # Sigmoid probability in [0, 1] for interpretable UI & confidence scoring
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        return [float(p) for p in probs]


def _lexical_rank_candidates(query: str, items: List[Dict[str, Any]]) -> List[str]:
    """Rank candidate node_ids by bilingual FR->EN lexical match score."""
    base_tokens = _normalize_tokens(query)
    expanded = set(base_tokens)
    for tok in base_tokens:
        if tok in _FR_EN_EXPANSIONS:
            expanded.update(_FR_EN_EXPANSIONS[tok])

    scored = []
    for it in items:
        hay = f"{it.get('text', '')} {it.get('caption') or ''}".lower()
        doc_toks = _normalize_tokens(hay)
        hits = sum(1 for kw in expanded if kw in doc_toks or kw in hay)
        scored.append((hits, it["node_id"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [nid for _, nid in scored]


def rrf_retrieve(
    retriever: MultimodalRetriever,
    query: str,
    pool_k: int = 20,
    rrf_k: int = 60,
    include_types: Optional[Tuple[str, ...]] = ("text", "table"),
) -> List[Dict[str, Any]]:
    """
    Reciprocal Rank Fusion (RRF) combining:
      - Dense CLIP cosine ranking
      - Bilingual FR->EN lexical ranking
    """
    text_emb = retriever.clip_manager.embed_text(query)
    raw_dense = get_local_vector_store(retriever.table_name).query_by_embedding(text_emb, top_k=max(pool_k * 3, 80))
    if include_types:
        raw_dense = [r for r in raw_dense if r.get("type") in include_types]

    if not raw_dense:
        return []

    dense_rank = {it["node_id"]: rank for rank, it in enumerate(raw_dense, start=1)}
    lex_order = _lexical_rank_candidates(query, raw_dense)
    lex_rank = {nid: rank for rank, nid in enumerate(lex_order, start=1)}

    fused: List[Dict[str, Any]] = []
    max_possible = (1.0 / (rrf_k + 1)) * 2.0
    for it in raw_dense:
        nid = it["node_id"]
        rrf_score = (1.0 / (rrf_k + dense_rank[nid])) + (1.0 / (rrf_k + lex_rank[nid]))
        norm_rrf = min(rrf_score / max_possible, 1.0)
        enriched = dict(it)
        enriched["score_before_rerank"] = round(float(norm_rrf), 4)
        enriched["score"] = enriched["score_before_rerank"]
        fused.append(enriched)

    fused.sort(key=lambda x: x["score_before_rerank"], reverse=True)
    return fused[:pool_k]


class MultimodalRAGPipelineV2:
    """Pipeline RAG Multimodal V2 complet avec VLM/CLIP, RRF, Reranker et sortie Pydantic."""

    def __init__(self):
        self.retriever = MultimodalRetriever(similarity_top_k=5)
        self.vlm_analyzer = VLMImageAnalyzer()

    def retrieve_and_rerank(
        self,
        query: str,
        top_k: int = 5,
        reranker_mode: RerankerMode = "finetuned",
        pool_k: int = 18,
    ) -> List[Dict[str, Any]]:
        candidates = rrf_retrieve(self.retriever, query, pool_k=pool_k)
        if not candidates:
            return []

        if reranker_mode == "none":
            for c in candidates:
                c["score_after_rerank"] = None
            return candidates[:top_k]

        reranker = CrossEncoderReranker.get_instance(reranker_mode)
        if reranker is None:
            return candidates[:top_k]

        passages = [c["text"][:650] for c in candidates]
        ce_scores = reranker.score_pairs(query, passages)
        for c, s in zip(candidates, ce_scores):
            c["score_after_rerank"] = round(float(s), 4)
            c["score"] = c["score_after_rerank"]

        candidates.sort(key=lambda x: x["score_after_rerank"], reverse=True)
        return candidates[:top_k]

    def run(
        self,
        query: str = "",
        image_input: Optional[Union[str, Path, Image.Image]] = None,
        reranker_mode: RerankerMode = "finetuned",
        top_k: int = 4,
        use_llm: bool = True,
    ) -> MultimodalRAGResponse:
        t0 = time.time()
        vlm_res: Optional[VLMAnalysisResult] = None
        uncertainties: List[str] = []

        # 1. Visual Analysis Gate (if photo provided)
        effective_query = query.strip()
        if image_input is not None:
            vlm_res = self.vlm_analyzer.analyze(image_input, user_hint=effective_query)
            if vlm_res.needs_clarification and not effective_query:
                return MultimodalRAGResponse(
                    query=effective_query or "[Image envoyée]",
                    reranker_mode=reranker_mode,
                    answer=(
                        "Je ne peux pas fournir une réponse documentaire fiable à partir de cette seule photographie. "
                        f"{vlm_res.description}"
                    ),
                    citations=[],
                    confidence_score=vlm_res.confidence,
                    uncertainties=[vlm_res.description],
                    clarification_needed=True,
                    clarification_question=vlm_res.clarification_question,
                    vlm_analysis=vlm_res,
                    latency_ms=round((time.time() - t0) * 1000, 1),
                )
            if vlm_res.needs_clarification:
                uncertainties.append(vlm_res.description)
            effective_query = f"{effective_query} {vlm_res.detected_category}".strip()

        if not effective_query:
            return MultimodalRAGResponse(
                query="",
                reranker_mode=reranker_mode,
                answer="Veuillez saisir une question technique ou joindre une photographie nette d'équipement.",
                citations=[],
                confidence_score=0.0,
                uncertainties=["Aucune requête textuelle ni image exploitable fournie."],
                clarification_needed=True,
                clarification_question="Quelle est votre question technique ou quel équipement souhaitez-vous inspecter ?",
                vlm_analysis=vlm_res,
                latency_ms=round((time.time() - t0) * 1000, 1),
            )

        # 2. RRF Retrieval + Cross-Encoder Reranking
        ranked = self.retrieve_and_rerank(effective_query, top_k=top_k, reranker_mode=reranker_mode)

        citations = [
            SourceCitation(
                node_id=r["node_id"],
                doc_name=r.get("doc_name") or "document.pdf",
                page=r.get("page"),
                node_type=r.get("type", "text"),
                score_before_rerank=float(r.get("score_before_rerank", r.get("score", 0.0))),
                score_after_rerank=r.get("score_after_rerank"),
                snippet=(r.get("text") or "")[:360].replace("\n", " ").strip(),
                image_path=r.get("image_path"),
                caption=r.get("caption"),
            )
            for r in ranked
        ]

        top_score = (
            citations[0].score_after_rerank
            if citations and citations[0].score_after_rerank is not None
            else (citations[0].score_before_rerank if citations else 0.0)
        )
        confidence = round(float(min(max(top_score, 0.0), 1.0)), 3)

        clarification_needed = False
        clarification_q = None
        if not citations or confidence < 0.35:
            clarification_needed = True
            clarification_q = (
                "Les passages retrouvés ont un faible score de pertinence. "
                "Pouvez-vous préciser le modèle d'équipement (ex: pompe centrifuge, compresseur Berg) ou le symptôme exact ?"
            )
            uncertainties.append(f"Score de pertinence maximal faible ({confidence:.2f}).")

        # 3. Grounded Answer Generation (Ollama local Qwen 2.5 or fast extractive synthesis)
        answer_text = ""
        if use_llm and citations:
            try:
                from langchain_core.messages import HumanMessage, SystemMessage
                from src.agent import _stream_ollama_direct, get_available_ollama_models

                base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
                model_pref = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
                avail = get_available_ollama_models(base_url)
                if avail:
                    chosen = model_pref if any(m == model_pref or m.startswith(f"{model_pref}:") for m in avail) else avail[0]
                    ctx = "\n".join(
                        f"[{c.doc_name} p.{c.page}] {c.snippet}" for c in citations[:2]
                    )
                    msgs = [
                        SystemMessage(
                            content=(
                                "Tu es MAINTiDOC, assistant technique de maintenance. Réponds en français en 3 phrases max "
                                "uniquement à partir du contexte fourni, en citant le fichier et la page. "
                                "Ne garantis jamais un diagnostic et ne pilote aucune machine."
                            )
                        ),
                        HumanMessage(content=f"Question : {effective_query}\n\nContexte :\n{ctx}"),
                    ]
                    answer_text = "".join(_stream_ollama_direct(msgs, model=chosen, base_url=base_url)).strip()
            except Exception as exc:
                logger.warning(f"Synthèse Ollama ignorée ({exc}), synthèse extractive utilisée.")

        if not answer_text:
            if citations:
                c0 = citations[0]
                answer_text = (
                    f"D'après **{c0.doc_name}** (page {c0.page}) : {c0.snippet}...\n\n"
                    "*(Synthèse extractive ancrée dans la documentation — aucun diagnostic garanti.)*"
                )
            else:
                answer_text = "Aucun passage documentaire pertinent trouvé pour cette requête."

        return MultimodalRAGResponse(
            query=query or effective_query,
            reranker_mode=reranker_mode,
            answer=answer_text,
            citations=citations,
            confidence_score=confidence,
            uncertainties=uncertainties,
            clarification_needed=clarification_needed,
            clarification_question=clarification_q,
            vlm_analysis=vlm_res,
            latency_ms=round((time.time() - t0) * 1000, 1),
        )

