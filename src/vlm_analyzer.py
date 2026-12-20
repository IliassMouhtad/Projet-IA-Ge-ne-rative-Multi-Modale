"""
Module d'Analyse d'Images avec VLM Ollama / Fallback CLIP Local (Étape 2 — L2.1)
- Vérifie automatiquement la qualité de l'image (netteté par Laplacien, luminosité, contraste).
- Si l'image est floue, trop sombre, surexposée ou hors sujet, refuse de deviner et formule
  une question de clarification précise au technicien.
- Utilise un VLM Ollama si présent (`qwen2.5vl:3b`, `qwen2.5-vl`, `llava`), sinon CLIP ViT-B/32 local.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from src.config import get_available_ollama_models
from src.embeddings import get_clip_manager
from src.schemas import ImageQualityReport, VLMAnalysisResult

logger = logging.getLogger(__name__)

# Industrial visual categories for zero-shot CLIP classification when no Ollama VLM is installed
_EQUIPMENT_PROMPTS: List[Tuple[str, str]] = [
    ("Pompe centrifuge / hydraulique", "a technical photo or diagram of an industrial centrifugal pump, impeller, mechanical seal, or piping"),
    ("Compresseur à vis / air comprimé", "a technical photo or diagram of an industrial rotary screw air compressor, pressure gauge, or oil filter"),
    ("Roulement / palier / moteur", "a technical photo or diagram of an industrial bearing, electric motor shaft, coupling, or mechanical gearbox"),
    ("Schéma technique / architecture / tableau", "a technical engineering schematic, block diagram, flowchart, chart, or maintenance table from a manual"),
    ("Convoyeur / manutention", "a technical photo or diagram of an industrial belt conveyor, rollers, or material handling machine"),
    ("Hors sujet / photo non technique", "a selfie, landscape, food, pet, blurred blank wall, or non-industrial everyday photo"),
]

_VLM_CANDIDATES = ("qwen2.5vl:3b", "qwen2.5vl:7b", "qwen2.5-vl", "llava", "minicpm-v", "moondream")


def assess_image_quality(image_input: Union[str, Path, Image.Image]) -> Tuple[Image.Image, ImageQualityReport]:
    """
    Compute sharpness (Laplacian variance), brightness, and contrast using pure NumPy + PIL.
    No OpenCV dependency required.
    """
    if isinstance(image_input, (str, Path)):
        img = Image.open(str(image_input)).convert("RGB")
    else:
        img = image_input.convert("RGB")

    w, h = img.size
    # Resize large photos to a standard analysis width for consistent Laplacian variance
    gray_img = img.convert("L")
    if max(w, h) > 512:
        scale = 512.0 / max(w, h)
        gray_img = gray_img.resize((max(32, int(w * scale)), max(32, int(h * scale))))

    arr = np.asarray(gray_img, dtype=np.float32)
    brightness_mean = float(np.mean(arr))
    contrast_std = float(np.std(arr))

    # 3x3 discrete Laplacian kernel: [0,1,0; 1,-4,1; 0,1,0]
    if arr.shape[0] >= 3 and arr.shape[1] >= 3:
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        sharpness_score = float(np.var(lap))
    else:
        sharpness_score = 0.0

    issues: List[str] = []
    if w < 64 or h < 64:
        issues.append(f"Résolution trop faible ({w}×{h} px).")
    if sharpness_score < 22.0:
        issues.append(f"Image trop floue (netteté={sharpness_score:.1f} < 22).")
    if brightness_mean < 32.0:
        issues.append(f"Image trop sombre (luminosité={brightness_mean:.1f}/255).")
    elif brightness_mean > 248.0 and contrast_std < 12.0:
        issues.append(f"Image surexposée ou quasi blanche (luminosité={brightness_mean:.1f}/255).")
    if contrast_std < 14.0:
        issues.append(f"Contraste insuffisant (écart-type={contrast_std:.1f} < 14).")

    report = ImageQualityReport(
        width=w,
        height=h,
        sharpness_score=round(sharpness_score, 2),
        brightness_mean=round(brightness_mean, 2),
        contrast_std=round(contrast_std, 2),
        is_acceptable=len(issues) == 0,
        issues=issues,
    )
    return img, report


def _find_ollama_vlm(base_url: str) -> Optional[str]:
    models = get_available_ollama_models(base_url)
    for m in models:
        ml = m.lower()
        if any(cand in ml for cand in _VLM_CANDIDATES):
            return m
    return None


def _analyze_with_ollama_vlm(img_path: Path, model_name: str, base_url: str, user_hint: str = "") -> Tuple[str, str, float]:
    """Call local Ollama VLM (`/api/chat` with base64 image) for grounded visual description."""
    img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    prompt = (
        "Tu es un assistant de maintenance industrielle (MAINTiDOC). "
        "Décris factuellement cet équipement ou schéma en français (2-3 phrases max : composant visible, "
        "anomalie apparente éventuelle, sans jamais garantir un diagnostic). "
    )
    if user_hint:
        prompt += f"Contexte technicien : {user_hint}"

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 140},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    desc = str(data.get("message", {}).get("content", "")).strip()
    return "Analyse VLM (équipement / schéma)", desc, 0.85


class VLMImageAnalyzer:
    """
    Analyseur multimodal d'images :
      1. Contrôle qualité (netteté, luminosité, contraste) -> refuse de deviner si mauvaise photo.
      2. Si un VLM Ollama (ex: qwen2.5vl:3b) est installé -> analyse VLM locale.
      3. Sinon -> fallback CLIP ViT-B/32 local (classification zéro-shot + détection hors-sujet).
    """

    def __init__(self, ollama_base_url: Optional[str] = None):
        self.ollama_base_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self._prompt_embs: Optional[np.ndarray] = None

    def _get_prompt_embeddings(self) -> np.ndarray:
        if self._prompt_embs is None:
            clip = get_clip_manager()
            texts = [p[1] for p in _EQUIPMENT_PROMPTS]
            self._prompt_embs = np.asarray(clip.embed_texts(texts), dtype=np.float32)
        return self._prompt_embs

    def analyze(
        self,
        image_input: Union[str, Path, Image.Image],
        user_hint: str = "",
        prefer_vlm: bool = True,
    ) -> VLMAnalysisResult:
        img, quality = assess_image_quality(image_input)

        # 1. Refuse to guess if quality fails
        if not quality.is_acceptable:
            reasons = " ; ".join(quality.issues)
            return VLMAnalysisResult(
                backend_used="rejected_quality",
                model_name="quality_gate",
                quality=quality,
                detected_category="Image inexploitable",
                description=f"Qualité d'image insuffisante pour une analyse fiable ({reasons}).",
                confidence=0.0,
                needs_clarification=True,
                clarification_question=(
                    "La photographie fournie est trop floue, trop sombre ou manque de contraste. "
                    "Pouvez-vous reprendre une photo nette bien éclairée de l'équipement (ou préciser son identifiant, ex. PUMP-101 / COMP-202) ?"
                ),
            )

        # 2. Try Ollama VLM if installed and image path is available
        if prefer_vlm and isinstance(image_input, (str, Path)) and Path(image_input).exists():
            vlm_model = _find_ollama_vlm(self.ollama_base_url)
            if vlm_model:
                try:
                    cat, desc, conf = _analyze_with_ollama_vlm(
                        Path(image_input), vlm_model, self.ollama_base_url, user_hint=user_hint
                    )
                    return VLMAnalysisResult(
                        backend_used="ollama_vlm",
                        model_name=vlm_model,
                        quality=quality,
                        detected_category=cat,
                        description=desc,
                        confidence=conf,
                        needs_clarification=False,
                    )
                except Exception as exc:
                    logger.warning(f"Ollama VLM '{vlm_model}' indisponible ({exc}), bascule sur CLIP local.")

        # 3. Local CLIP ViT-B/32 fallback (zero-shot classification + off-topic guard)
        clip = get_clip_manager()
        img_emb = np.asarray(clip.embed_image(img), dtype=np.float32)
        prompt_embs = self._get_prompt_embeddings()
        sims = prompt_embs @ img_emb

        # Softmax over scaled cosine similarities for interpretable confidence
        logits = (sims - float(np.max(sims))) * 14.0
        probs = np.exp(logits) / np.sum(np.exp(logits))
        best_idx = int(np.argmax(probs))
        best_cat = _EQUIPMENT_PROMPTS[best_idx][0]
        best_prob = float(probs[best_idx])
        raw_sim = float(sims[best_idx])

        is_off_topic = best_idx == len(_EQUIPMENT_PROMPTS) - 1
        needs_clarification = is_off_topic or best_prob < 0.35 or raw_sim < 0.20

        if is_off_topic:
            return VLMAnalysisResult(
                backend_used="clip_local",
                model_name=clip.model_name,
                quality=quality,
                detected_category=best_cat,
                description="L'image ne semble pas correspondre à un équipement industriel ni à un schéma technique du corpus.",
                confidence=round(best_prob, 3),
                needs_clarification=True,
                clarification_question=(
                    "Cette image semble hors sujet par rapport aux équipements de maintenance indexés. "
                    "Pouvez-vous confirmer de quel équipement il s'agit ou envoyer un schéma/photo technique ?"
                ),
            )

        clarification_q = None
        if needs_clarification:
            clarification_q = (
                f"L'analyse visuelle CLIP est incertaine (catégorie probable : {best_cat}, confiance {best_prob:.0%}). "
                "Pouvez-vous préciser l'équipement concerné ou le symptôme observé ?"
            )

        desc = (
            f"Analyse visuelle CLIP ({clip.model_name}) : l'image correspond le plus probablement à « {best_cat} » "
            f"(confiance {best_prob:.0%}, similarité cosinus {raw_sim:.2f})."
        )
        return VLMAnalysisResult(
            backend_used="clip_local",
            model_name=clip.model_name,
            quality=quality,
            detected_category=best_cat,
            description=desc,
            confidence=round(best_prob, 3),
            needs_clarification=needs_clarification,
            clarification_question=clarification_q,
        )

