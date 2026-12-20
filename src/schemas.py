"""
Schémas Pydantic Structurés — Étape 2 : IA Multimodale & Reranker (L2.2 / L2.6)
Garantit des réponses typées incluant :
  - Citations vérifiables (fichier, page, score avant/après reranking)
  - Score de confiance
  - Incertitudes explicites
  - Demande de clarification en cas d'image floue, sombre ou d'ambiguïté
"""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ImageQualityReport(BaseModel):
    """Contrôle qualité automatique d'une photographie (netteté, luminosité, contraste)."""

    width: int
    height: int
    sharpness_score: float = Field(..., description="Variance du Laplacien (netteté ; < 25 = flou)")
    brightness_mean: float = Field(..., description="Luminosité moyenne 0-255 (< 35 trop sombre, > 235 surexposé)")
    contrast_std: float = Field(..., description="Écart-type du contraste (< 18 = contraste trop faible)")
    is_acceptable: bool = Field(..., description="True si la photo est exploitable")
    issues: List[str] = Field(default_factory=list, description="Liste des défauts détectés")


class VLMAnalysisResult(BaseModel):
    """Résultat structuré de l'analyse d'image par VLM Ollama ou fallback CLIP local (L2.1)."""

    backend_used: Literal["ollama_vlm", "clip_local", "rejected_quality"] = Field(...)
    model_name: str
    quality: ImageQualityReport
    detected_category: str = Field(..., description="Catégorie technique estimée (pompe, compresseur, schéma, etc.)")
    description: str = Field(..., description="Description visuelle factuelle sans diagnostic garanti")
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_clarification: bool = Field(default=False)
    clarification_question: Optional[str] = Field(default=None)


class SourceCitation(BaseModel):
    """Citation vérifiable d'un passage ou d'une figure avec scores avant/après reranking."""

    node_id: str
    doc_name: str
    page: Optional[int] = None
    node_type: str = "text"
    score_before_rerank: float = Field(..., description="Score de fusion RRF avant reranking")
    score_after_rerank: Optional[float] = Field(default=None, description="Score Cross-Encoder après reranking")
    snippet: str = Field(..., description="Extrait vérifiable du document source")
    image_path: Optional[str] = None
    caption: Optional[str] = None


class MultimodalRAGResponse(BaseModel):
    """Sortie structurée finale du pipeline RAG Multimodal V2 (L2.2 / L2.6)."""

    query: str
    reranker_mode: Literal["none", "base", "finetuned"]
    answer: str
    citations: List[SourceCitation] = Field(default_factory=list)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    uncertainties: List[str] = Field(default_factory=list)
    clarification_needed: bool = Field(default=False)
    clarification_question: Optional[str] = Field(default=None)
    vlm_analysis: Optional[VLMAnalysisResult] = Field(default=None)
    latency_ms: float = Field(default=0.0)

