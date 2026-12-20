import re
import sys
import logging
from typing import List, Dict, Any, Union, Optional, Set
from pathlib import Path
from PIL import Image
import psycopg2

# Ensure UTF-8 printing on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.config import (
    PG_TABLE_NAME,
    DB_HOST,
    DB_PORT,
    DB_NAME,
    DB_USER,
    DB_PASSWORD,
    get_active_vector_backend,
)
from src.embeddings import get_clip_manager
from src.storage import get_local_vector_store

logger = logging.getLogger(__name__)

# Bilingual FR -> EN technical expansion to bridge French queries with English PDFs in CLIP
_FR_EN_EXPANSIONS: Dict[str, List[str]] = {
    "formule": ["formula", "equation", "softmax", "sqrt", "dk", "scaled", "dot-product", "attention(q"],
    "fomule": ["formula", "equation", "softmax", "sqrt", "dk", "scaled", "dot-product", "attention(q"],
    "equation": ["formula", "softmax", "sqrt", "dk", "attention(q"],
    "attention": ["attention", "scaled", "dot-product", "softmax", "queries", "keys", "values"],
    "echelle": ["scaled", "scaling", "sqrt", "dk"],
    "facteur": ["scaling", "factor", "sqrt", "dk"],
    "architecture": ["architecture", "encoder", "decoder", "figure", "stack", "layers", "sub-layers"],
    "encodeur": ["encoder", "stack", "layers", "sub-layers", "residual"],
    "decodeur": ["decoder", "stack", "layers", "masked", "sub-layers"],
    "tableau": ["table", "bleu", "flops", "cost", "results"],
    "tableaux": ["table", "bleu", "flops", "cost", "results"],
    "resultat": ["results", "bleu", "table", "score"],
    "resultats": ["results", "bleu", "table", "score"],
    "entrainement": ["training", "cost", "flops", "gpus", "adam", "optimizer"],
    "cout": ["cost", "flops", "training"],
    "couts": ["cost", "flops", "training"],
    "positionnel": ["positional", "encoding", "sin", "cos"],
    "encodage": ["encoding", "positional", "sin", "cos"],
    "tete": ["head", "multi-head", "concat"],
    "tetes": ["heads", "multi-head", "concat"],
    "figure": ["figure", "diagram", "architecture"],
    "pompe": ["pump", "pumping", "impeller", "centrifugal"],
    "pompes": ["pump", "pumping", "impeller", "centrifugal"],
    "compresseur": ["compressor", "screw", "compressed", "air"],
    "compresseurs": ["compressor", "screw", "compressed", "air"],
    "roulement": ["bearing", "bearings", "lubrication", "vibration"],
    "roulements": ["bearing", "bearings", "lubrication", "vibration"],
    "fuite": ["leak", "leaks", "leakage", "seal", "packing"],
    "fuites": ["leak", "leaks", "leakage", "seal", "packing"],
    "joint": ["seal", "seals", "packing", "mechanical"],
    "garniture": ["seal", "packing", "mechanical"],
    "lubrification": ["lubrication", "oil", "grease", "bearing"],
    "huile": ["oil", "lubrication", "lubricant", "filter"],
    "filtre": ["filter", "separator", "intake"],
    "pression": ["pressure", "bar", "psi", "head", "suction"],
    "vibration": ["vibration", "alignment", "bearing", "cavitation"],
    "vibrations": ["vibration", "alignment", "bearing", "cavitation"],
    "alignement": ["alignment", "shaft", "coupling"],
    "entretien": ["maintenance", "preventive", "predictive", "inspection"],
    "maintenance": ["maintenance", "preventive", "predictive", "inspection"],
    "comprime": ["compressed", "air", "compressor"],
}

_STOPWORDS: Set[str] = {
    "quelle", "quel", "quels", "quelles", "est", "sont", "les", "des", "une", "pour",
    "dans", "avec", "sur", "par", "que", "qui", "quoi", "comment", "plus", "moins",
    "what", "which", "how", "the", "and", "for", "with", "from", "that", "this", "are",
}


def _normalize_tokens(text: str) -> Set[str]:
    lowered = text.lower()
    for src, dst in [("é", "e"), ("è", "e"), ("ê", "e"), ("à", "a"), ("ù", "u"), ("ô", "o"), ("î", "i"), ("ç", "c")]:
        lowered = lowered.replace(src, dst)
    raw = re.findall(r"[a-z0-9_]+", lowered)
    return {t for t in raw if len(t) >= 2 and t not in _STOPWORDS}


def _hybrid_rerank_text_results(query_str: str, candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    """Combine CLIP cosine similarity with bilingual lexical matching so French/typo queries hit exact formulas & tables."""
    if not candidates:
        return []

    base_tokens = _normalize_tokens(query_str)
    expanded_tokens = set(base_tokens)
    for tok in base_tokens:
        if tok in _FR_EN_EXPANSIONS:
            expanded_tokens.update(_FR_EN_EXPANSIONS[tok])

    if not expanded_tokens:
        return candidates[:top_k]

    scored: List[Dict[str, Any]] = []
    for item in candidates:
        clip_score = float(item.get("score", 0.0))
        haystack = f"{item.get('text', '')} {item.get('caption') or ''}".lower()
        doc_tokens = _normalize_tokens(haystack)

        hits = sum(1 for kw in expanded_tokens if kw in doc_tokens or kw in haystack)
        lexical_score = min(hits / max(len(expanded_tokens), 1), 1.0)

        formula_bonus = 0.0
        if any(k in base_tokens for k in ("formule", "fomule", "equation", "formula")) and (
            "softmax" in haystack and ("dk" in haystack or "√" in haystack)
        ):
            formula_bonus = 0.25

        combined = 0.65 * clip_score + 0.35 * lexical_score + formula_bonus
        enriched = dict(item)
        enriched["clip_score"] = clip_score
        enriched["score"] = min(combined, 1.0)
        scored.append(enriched)

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


class MultimodalRetriever:
    """
    Multimodal Retriever querying the PGVector database for text, tables, and images.
    Accepts EITHER text OR an image as the search query.
    Calculates cosine similarity in the shared 512-dim CLIP latent space.
    """

    def __init__(self, table_name: str = PG_TABLE_NAME, similarity_top_k: int = 4):
        self.table_name = table_name
        self.similarity_top_k = similarity_top_k
        self.clip_manager = get_clip_manager()

    def _query_pgvector_by_embedding(
        self, query_embedding: List[float], top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Query the active vector store (Local SQLite+NumPy or PGVector) using cosine similarity.
        """
        if get_active_vector_backend() == "local":
            return get_local_vector_store(self.table_name).query_by_embedding(query_embedding, top_k=top_k)

        table = f"data_{self.table_name}"
        embedding_str = "[" + ",".join(f"{x:.6f}" for x in query_embedding) + "]"
        
        results = []
        try:
            conn = psycopg2.connect(
                host=DB_HOST,
                port=DB_PORT,
                dbname=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD,
            )
            cur = conn.cursor()
            
            # Use PGVector cosine distance <=> (1 - distance = cosine similarity)
            sql = f"""
                SELECT 
                    id,
                    text,
                    metadata_,
                    1 - (embedding <=> %s::vector) AS similarity_score
                FROM {table}
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s;
            """
            cur.execute(sql, (embedding_str, embedding_str, top_k))
            rows = cur.fetchall()
            
            for row in rows:
                node_id, text, metadata, score = row
                meta = metadata or {}
                results.append({
                    "node_id": node_id,
                    "score": float(score) if score is not None else 0.0,
                    "type": meta.get("type", "unknown"),
                    "page": meta.get("page"),
                    "doc_name": meta.get("doc_name"),
                    "metadata": meta,
                    "text": text or "",
                    "image_path": meta.get("image_path"),
                    "caption": meta.get("caption"),
                })

            cur.close()
            conn.close()
        except Exception as e:
            logger.error(f"Error querying PGVector: {e}")
            raise e

        return results

    def retrieve_by_text(self, query_str: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve top-k multimodal results using hybrid CLIP + bilingual lexical reranking."""
        k = top_k or self.similarity_top_k
        logger.info(f"Retrieving with text query: '{query_str}' (top_k={k})")
        text_emb = self.clip_manager.embed_text(query_str)
        pool_k = max(k * 10, 50)
        candidates = self._query_pgvector_by_embedding(text_emb, top_k=pool_k)
        return _hybrid_rerank_text_results(query_str, candidates, top_k=k)

    def retrieve_by_image(
        self, image_input: Union[str, Path, Image.Image], top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k multimodal results using an image query."""
        k = top_k or self.similarity_top_k
        img_desc = str(image_input) if isinstance(image_input, (str, Path)) else "PIL Image"
        logger.info(f"Retrieving with image query: {img_desc} (top_k={k})")
        img_emb = self.clip_manager.embed_image(image_input)
        return self._query_pgvector_by_embedding(img_emb, top_k=k)

    def retrieve(
        self, query: Union[str, Path, Image.Image], top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Unified retrieval function accepting either text or image query.
        Automatically detects input modality.
        """
        # If PIL Image instance
        if isinstance(query, Image.Image):
            return self.retrieve_by_image(query, top_k=top_k)

        # If string or Path, check if it points to an existing image file
        if isinstance(query, (str, Path)):
            query_path = Path(query)
            image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
            if query_path.exists() and query_path.suffix.lower() in image_extensions:
                return self.retrieve_by_image(query_path, top_k=top_k)
            else:
                return self.retrieve_by_text(str(query), top_k=top_k)

        raise ValueError(f"Unsupported query type: {type(query)}")

    def print_results(self, query: Any, results: List[Dict[str, Any]]):
        """Display readable formatted results for console and inspection."""
        query_desc = str(query) if not isinstance(query, Image.Image) else "PIL Image Query"
        print(f"\n{'='*75}")
        print(f"MULTIMODAL RESULTS FOR: '{query_desc}'")
        print(f"{'='*75}")
        if not results:
            print("No matching items found.")
            return

        for i, res in enumerate(results, start=1):
            node_type = res["type"].upper()
            page = res["page"]
            score = f"{res['score']:.4f}"
            print(f"\n--- [Result #{i}] Type: {node_type} | Page: {page} | Cosine Similarity: {score} ---")
            if res["type"] == "image":
                print(f" Image Path : {res.get('image_path')}")
                print(f" Caption    : {res.get('caption')}")
            content_preview = res['text'][:280].replace('\n', ' ')
            print(f" Content    : {content_preview}...")
        print(f"{'='*75}\n")
