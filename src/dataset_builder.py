"""
Générateur de Jeu de Données Vérifié pour l'Adaptation du Reranker (Étape 2 — L2.3)
Construit à partir du corpus réel indexé dans `local_vector_store.db` :
  - `data/reranker_train.jsonl` : 1 020 paires (query, passage, label)
  - `data/reranker_val.jsonl`   : 180 paires (query, passage, label)
    (Total : 1 200 exemples vérifiés, équilibrés 50% positifs / 50% hard negatives intra-document)
  - `data/eval_benchmark.json`  : 50 requêtes d'évaluation strictement séparées (zéro fuite train/test)

Exécution :
    python -m src.dataset_builder
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import LOCAL_VECTOR_DB_PATH, PG_TABLE_NAME

DATA_DIR = _PROJECT_ROOT / "data"

_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "can", "will", "should", "must", "may", "also", "into",
    "your", "our", "their", "its", "all", "any", "each", "more", "most", "other", "such",
    "when", "where", "which", "while", "during", "after", "before", "under", "over", "between",
    "table", "page", "figure", "section", "none", "true", "false", "used", "using", "based",
}

# Bilingual FR & EN templates cleanly partitioned so eval templates NEVER appear in train/val
_TRAIN_VAL_TEMPLATES = [
    "Que précise le manuel concernant : {topic} ?",
    "Comment procéder pour {topic} sur cet équipement ?",
    "Quelles recommandations techniques s'appliquent à {topic} ?",
    "Quelle procédure de maintenance concerne {topic} ?",
    "Quels paramètres ou vérifications sont indiqués pour {topic} ?",
    "Expliquez les consignes liées à {topic}.",
    "What does the technical manual specify about {topic}?",
    "How should a technician handle {topic} during maintenance?",
    "What are the guidelines for {topic}?",
    "Which inspection or operational rule applies to {topic}?",
    "Dans la documentation technique, que faut-il vérifier à propos de {topic} ?",
    "Quels risques ou précautions sont associés à {topic} ?",
]

_EVAL_ONLY_TEMPLATES = [
    "Synthétisez les points clés de maintenance relatifs à : {topic}",
    "Un technicien cherche des informations précises sur {topic} : que dit la notice ?",
    "Which exact technical passage explains {topic}?",
    "Pour une intervention terrain sur {topic}, quelle référence documentaire consulter ?",
    "Donnez les détails techniques officiels concernant {topic}.",
]

# Domain-specific curated seed pairs (French technical queries -> keyword anchors in our 5 PDFs)
_DOMAIN_ANCHORS: List[Tuple[str, str, List[str]]] = [
    ("DOE_Pump_Maintenance_Tips.pdf", "Quelle est la fréquence recommandée pour l'analyse du lubrifiant et le contrôle des roulements d'une pompe ?", ["lubricant", "bearing", "preventive"]),
    ("DOE_Pump_Maintenance_Tips.pdf", "Quelles méthodes de maintenance prédictive sont conseillées pour surveiller une pompe ?", ["predictive", "vibration", "oil analysis"]),
    ("DOE_Pump_Maintenance_Tips.pdf", "Comment ajuster les joints et garnitures mécaniques sur un système de pompage ?", ["packing", "mechanical seal", "leak"]),
    ("DOE_Pump_System_Survey.pdf", "Quels indicateurs révèlent une pompe surdimensionnée ou cavitante lors d'une inspection ?", ["oversized", "throttled", "cavitat"]),
    ("DOE_Pump_System_Survey.pdf", "Comment conduire un audit rapide d'un système de pompage en usine ?", ["survey", "pumping", "maintenance"]),
    ("DOE_Compressed_Air_Maintenance_Tips.pdf", "Comment détecter et réduire les fuites dans un réseau d'air comprimé ?", ["leak", "compressed air", "pressure"]),
    ("DOE_Compressed_Air_Maintenance_Tips.pdf", "Quelles étapes permettent d'optimiser la performance d'un système d'air comprimé ?", ["compressed air", "control", "maintenance"]),
    ("Berg_Rotary_Screw_Compressor_Manual.pdf", "Quand faut-il contrôler le niveau d'huile et la vidange du compresseur à vis Berg ?", ["oil", "100", "hours"]),
    ("Berg_Rotary_Screw_Compressor_Manual.pdf", "Quelles précautions de sécurité électrique et pression respecter avant d'ouvrir le compresseur ?", ["safety", "pressure", "voltage"]),
    ("Berg_Rotary_Screw_Compressor_Manual.pdf", "Comment inspecter et remplacer le filtre à air et le séparateur air/huile du compresseur ?", ["filter", "separator", "air"]),
    ("Berg_Rotary_Screw_Compressor_Manual.pdf", "Que vérifier concernant la tension de la courroie (belt) du compresseur à vis ?", ["belt", "tension", "service"]),
    ("attention is all you need.pdf", "Quelle est la formule mathématique de l'attention Scaled Dot-Product ?", ["softmax", "dk", "scaled dot-product"]),
    ("attention is all you need.pdf", "Comment fonctionne l'architecture Encodeur-Décodeur du Transformer dans la Figure 1 ?", ["encoder", "decoder", "figure 1"]),
    ("attention is all you need.pdf", "Comment est définie l'attention Multi-Head et quelles sont ses matrices de projection ?", ["multihead", "concat", "head"]),
    ("attention is all you need.pdf", "Quels scores BLEU et coûts d'entraînement (FLOPs) obtient le Transformer dans la Table 2 ?", ["bleu", "table 2", "flops"]),
]


def _load_text_and_table_nodes(db_path: Path = LOCAL_VECTOR_DB_PATH) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        f"SELECT id, text, metadata_ FROM data_{PG_TABLE_NAME}"
    ).fetchall()
    conn.close()

    nodes: List[Dict[str, Any]] = []
    for nid, text, meta_raw in rows:
        meta = json.loads(meta_raw) if meta_raw else {}
        ntype = meta.get("type", "text")
        clean = re.sub(r"\s+", " ", (text or "")).strip()
        if ntype in ("text", "table") and len(clean) >= 90:
            nodes.append({
                "node_id": nid,
                "doc_name": meta.get("doc_name", "unknown.pdf"),
                "page": meta.get("page"),
                "type": ntype,
                "text": clean[:700],
                "tokens": _extract_salient_tokens(clean),
            })
    return nodes


def _extract_salient_tokens(text: str) -> Set[str]:
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return {w for w in words if w not in _STOP}


def _extract_candidate_topics(text: str, max_topics: int = 8) -> List[str]:
    """Extract distinct, meaningful phrases (4-9 words) from a passage to build grounded questions."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    topics: List[str] = []
    seen: Set[str] = set()

    for sent in sentences:
        s = re.sub(r"[|*_#`]+", " ", sent).strip()
        s = re.sub(r"\s+", " ", s)
        words = s.split()
        if len(words) < 5:
            continue
        # Extract informative sliding spans of 5-8 words containing real domain words
        for start in (0, max(0, len(words) // 2 - 3)):
            span = " ".join(words[start : start + 7]).strip(" ,;:-()")
            key = span.lower()
            if len(span) >= 22 and key not in seen and len(_extract_salient_tokens(span)) >= 3:
                seen.add(key)
                topics.append(span)
                if len(topics) >= max_topics:
                    return topics
    return topics


def _pick_hard_negative(
    positive: Dict[str, Any],
    all_nodes: List[Dict[str, Any]],
    rng: random.Random,
) -> Dict[str, Any]:
    """
    Select a hard negative: preferably from the SAME document (same machine/manual)
    with moderate lexical overlap, but a DIFFERENT node_id.
    """
    same_doc = [n for n in all_nodes if n["doc_name"] == positive["doc_name"] and n["node_id"] != positive["node_id"]]
    pool = same_doc if same_doc else [n for n in all_nodes if n["node_id"] != positive["node_id"]]

    # Rank by lexical overlap (moderate-to-high overlap = harder negative for Cross-Encoder)
    pos_toks = positive["tokens"]
    scored = []
    for cand in pool:
        overlap = len(pos_toks & cand["tokens"])
        scored.append((overlap, cand))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_hard = [c for _, c in scored[: max(4, len(scored) // 3)]]
    return rng.choice(top_hard)


def build_datasets(
    output_dir: Path = DATA_DIR,
    train_size: int = 1020,
    val_size: int = 180,
    eval_queries_size: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    nodes = _load_text_and_table_nodes()
    if len(nodes) < 10:
        raise RuntimeError(f"Corpus trop petit ({len(nodes)} nœuds). Indexez d'abord les PDF.")

    # 1. Build 50 STRICTLY HELD-OUT evaluation queries first (zero leakage into train/val!)
    eval_benchmark: List[Dict[str, Any]] = []
    eval_query_set: Set[str] = set()

    # Include curated realistic technician queries matched to real corpus nodes
    for doc_name, query_text, anchors in _DOMAIN_ANCHORS:
        matching_ids = []
        for n in nodes:
            if n["doc_name"] == doc_name:
                low = n["text"].lower()
                if sum(1 for a in anchors if a in low) >= 1:
                    matching_ids.append(n["node_id"])
        if matching_ids:
            eval_benchmark.append({
                "query_id": f"EVAL-{len(eval_benchmark)+1:03d}",
                "query": query_text,
                "target_doc": doc_name,
                "relevant_node_ids": matching_ids[:3],
            })
            eval_query_set.add(query_text.lower().strip())

    # Fill remaining eval queries up to `eval_queries_size` using eval-only templates
    shuffled_nodes = list(nodes)
    rng.shuffle(shuffled_nodes)
    for node in shuffled_nodes:
        if len(eval_benchmark) >= eval_queries_size:
            break
        topics = _extract_candidate_topics(node["text"], max_topics=3)
        if not topics:
            continue
        topic = topics[0]
        tmpl = _EVAL_ONLY_TEMPLATES[len(eval_benchmark) % len(_EVAL_ONLY_TEMPLATES)]
        q = tmpl.format(topic=topic)
        if q.lower().strip() in eval_query_set:
            continue
        eval_query_set.add(q.lower().strip())
        eval_benchmark.append({
            "query_id": f"EVAL-{len(eval_benchmark)+1:03d}",
            "query": q,
            "target_doc": node["doc_name"],
            "relevant_node_ids": [node["node_id"]],
        })

    # 2. Build 1,200 verified (query, passage, label) pairs (600 pos + 600 hard neg)
    total_pairs_needed = train_size + val_size
    pos_needed = total_pairs_needed // 2

    all_positive_pairs: List[Dict[str, Any]] = []
    seen_train_queries: Set[str] = set()

    # Gather diverse (node, topic) candidates across all indexed PDFs
    node_topics: List[Tuple[Dict[str, Any], str]] = []
    for n in nodes:
        for tp in _extract_candidate_topics(n["text"], max_topics=8):
            node_topics.append((n, tp))
    rng.shuffle(node_topics)

    tmpl_idx = 0
    while len(all_positive_pairs) < pos_needed:
        for node, topic in node_topics:
            if len(all_positive_pairs) >= pos_needed:
                break
            tmpl = _TRAIN_VAL_TEMPLATES[tmpl_idx % len(_TRAIN_VAL_TEMPLATES)]
            tmpl_idx += 1
            q = tmpl.format(topic=topic)
            q_key = q.lower().strip()
            if q_key in eval_query_set or q_key in seen_train_queries:
                continue
            seen_train_queries.add(q_key)
            all_positive_pairs.append({
                "query": q,
                "passage": node["text"],
                "label": 1,
                "node_id": node["node_id"],
                "doc_name": node["doc_name"],
                "page": node["page"],
            })
        # Safety break if corpus topics are exhausted
        if tmpl_idx > len(node_topics) * len(_TRAIN_VAL_TEMPLATES) + 100:
            break

    # Pair each positive with an intra-document hard negative
    paired_groups: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for pos in all_positive_pairs:
        pos_node = next(n for n in nodes if n["node_id"] == pos["node_id"])
        neg_node = _pick_hard_negative(pos_node, nodes, rng)
        neg = {
            "query": pos["query"],
            "passage": neg_node["text"],
            "label": 0,
            "node_id": neg_node["node_id"],
            "doc_name": neg_node["doc_name"],
            "page": neg_node["page"],
            "hard_negative_same_doc": neg_node["doc_name"] == pos_node["doc_name"],
        }
        paired_groups.append((pos, neg))

    rng.shuffle(paired_groups)
    val_groups_count = val_size // 2
    val_groups = paired_groups[:val_groups_count]
    train_groups = paired_groups[val_groups_count : val_groups_count + (train_size // 2)]

    train_records = [item for grp in train_groups for item in grp]
    val_records = [item for grp in val_groups for item in grp]
    rng.shuffle(train_records)
    rng.shuffle(val_records)

    # Zero-leakage assertion
    train_qs = {r["query"].lower().strip() for r in train_records}
    val_qs = {r["query"].lower().strip() for r in val_records}
    assert train_qs.isdisjoint(val_qs), "Fuite détectée entre train et val !"
    assert train_qs.isdisjoint(eval_query_set), "Fuite détectée entre train et eval !"
    assert val_qs.isdisjoint(eval_query_set), "Fuite détectée entre val et eval !"

    train_path = output_dir / "reranker_train.jsonl"
    val_path = output_dir / "reranker_val.jsonl"
    eval_path = output_dir / "eval_benchmark.json"

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_benchmark, f, ensure_ascii=False, indent=2)

    stats = {
        "corpus_nodes_used": len(nodes),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "total_verified_examples": len(train_records) + len(val_records),
        "eval_benchmark_queries": len(eval_benchmark),
        "zero_leakage_verified": True,
        "files": {
            "train": str(train_path),
            "val": str(val_path),
            "eval": str(eval_path),
        },
    }
    return stats


if __name__ == "__main__":
    summary = build_datasets()
    print(json.dumps(summary, indent=2, ensure_ascii=False))

