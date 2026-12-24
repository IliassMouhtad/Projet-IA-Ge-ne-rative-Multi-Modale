"""
Évaluation Comparative des 3 Configurations de Reranking (Étape 2 — L2.5)
Compare strictement sur le jeu de test séparé `data/eval_benchmark.json` (50 requêtes, zéro fuite) :
  1. Sans reranker (Fusion RRF : CLIP + Lexical FR/EN)
  2. Avec reranker initial (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` zéro-shot)
  3. Avec reranker adapté (`models/reranker_v1` fine-tuné localement sur CPU)

Métriques calculées :
  - nDCG@5
  - MRR@10
  - Recall@5
  - Latence moyenne par requête (ms)

Génère automatiquement :
  - `data/eval_results.json`
  - `docs/ETAPE2_RAPPORT_METRIQUES.md`

Exécution :
    python -m src.evaluate_reranker
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.multimodal_rag import FINETUNED_RERANKER_DIR, MultimodalRAGPipelineV2, RerankerMode

EVAL_BENCHMARK_PATH = _PROJECT_ROOT / "data" / "eval_benchmark.json"
EVAL_RESULTS_PATH = _PROJECT_ROOT / "data" / "eval_results.json"
REPORT_MD_PATH = _PROJECT_ROOT / "docs" / "ETAPE2_RAPPORT_METRIQUES.md"


def dcg_at_k(rels: List[int], k: int) -> float:
    score = 0.0
    for i, r in enumerate(rels[:k], start=1):
        if r > 0:
            score += (2**r - 1) / math.log2(i + 1)
    return score


def ndcg_at_k(retrieved_ids: List[str], relevant_ids: set[str], k: int = 5) -> float:
    rels = [1 if rid in relevant_ids else 0 for rid in retrieved_ids[:k]]
    ideal = [1] * min(len(relevant_ids), k)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(rels, k) / idcg if idcg > 0 else 0.0


def mrr_at_k(retrieved_ids: List[str], relevant_ids: set[str], k: int = 10) -> float:
    for rank, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_ids: List[str], relevant_ids: set[str], k: int = 5) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for rid in retrieved_ids[:k] if rid in relevant_ids)
    return hits / min(len(relevant_ids), k)


def evaluate_all() -> Dict[str, Any]:
    with open(EVAL_BENCHMARK_PATH, "r", encoding="utf-8") as f:
        benchmark: List[Dict[str, Any]] = json.load(f)

    pipeline = MultimodalRAGPipelineV2()
    modes: List[RerankerMode] = ["none", "base", "finetuned"]
    summary: Dict[str, Any] = {
        "benchmark_queries": len(benchmark),
        "modes": {},
    }

    for mode in modes:
        print(f"\n[EVAL] Évaluation du mode '{mode}' sur {len(benchmark)} requêtes...")
        ndcg5_list: List[float] = []
        mrr10_list: List[float] = []
        rec5_list: List[float] = []
        lat_ms_list: List[float] = []

        # Warm-up 1 call so model load time doesn't skew per-query average latency
        pipeline.retrieve_and_rerank(benchmark[0]["query"], top_k=10, reranker_mode=mode, pool_k=18)

        for item in benchmark:
            q = item["query"]
            rel = set(item["relevant_node_ids"])
            t0 = time.time()
            res = pipeline.retrieve_and_rerank(q, top_k=10, reranker_mode=mode, pool_k=18)
            dt_ms = (time.time() - t0) * 1000.0

            ret_ids = [r["node_id"] for r in res]
            ndcg5_list.append(ndcg_at_k(ret_ids, rel, k=5))
            mrr10_list.append(mrr_at_k(ret_ids, rel, k=10))
            rec5_list.append(recall_at_k(ret_ids, rel, k=5))
            lat_ms_list.append(dt_ms)

        mode_stats = {
            "nDCG@5": round(sum(ndcg5_list) / len(ndcg5_list), 4),
            "MRR@10": round(sum(mrr10_list) / len(mrr10_list), 4),
            "Recall@5": round(sum(rec5_list) / len(rec5_list), 4),
            "avg_latency_ms": round(sum(lat_ms_list) / len(lat_ms_list), 1),
        }
        summary["modes"][mode] = mode_stats
        print(f"  -> {mode}: {mode_stats}")

    # Load training metrics if available
    train_metrics_path = FINETUNED_RERANKER_DIR / "training_metrics.json"
    if train_metrics_path.exists():
        summary["training_metrics"] = json.loads(train_metrics_path.read_text(encoding="utf-8"))

    EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(summary)
    return summary


def _write_markdown_report(summary: Dict[str, Any]):
    m_none = summary["modes"]["none"]
    m_base = summary["modes"]["base"]
    m_ft = summary["modes"]["finetuned"]
    tm = summary.get("training_metrics", {})

    delta_ndcg_vs_none = m_ft["nDCG@5"] - m_none["nDCG@5"]
    delta_mrr_vs_none = m_ft["MRR@10"] - m_none["MRR@10"]
    delta_ndcg_vs_base = m_ft["nDCG@5"] - m_base["nDCG@5"]
    delta_mrr_vs_base = m_ft["MRR@10"] - m_base["MRR@10"]

    md = f"""# Étape 2 — Rapport Comparatif des Métriques de Reranking (L2.5)

> *Note méthodologique (MAINTiDOC)* : les résultats ci-dessous correspondent aux **mesures expérimentales observées** sur le jeu d'évaluation strictement séparé `data/eval_benchmark.json` (**{summary['benchmark_queries']} requêtes**, zéro fuite train/val/test), et non à des garanties universelles.

---

## 1. Tableau Comparatif (`nDCG@5`, `MRR@10`, `Recall@5`, Latence)

| Configuration | nDCG@5 | MRR@10 | Recall@5 | Latence moyenne / requête |
|---|---:|---:|---:|---:|
| **1. Sans reranker** (RRF : CLIP + Lexical FR/EN) | `{m_none['nDCG@5']:.4f}` | `{m_none['MRR@10']:.4f}` | `{m_none['Recall@5']:.4f}` | `{m_none['avg_latency_ms']:.1f} ms` |
| **2. Reranker initial** (`mmarco-mMiniLMv2` zéro-shot) | `{m_base['nDCG@5']:.4f}` | `{m_base['MRR@10']:.4f}` | `{m_base['Recall@5']:.4f}` | `{m_base['avg_latency_ms']:.1f} ms` |
| **3. Reranker adapté** (`models/reranker_v1` fine-tuné) | **`{m_ft['nDCG@5']:.4f}`** | **`{m_ft['MRR@10']:.4f}`** | **`{m_ft['Recall@5']:.4f}`** | `{m_ft['avg_latency_ms']:.1f} ms` |

### Gains observés du reranker adapté (`reranker_v1`)
- **vs Sans reranker (RRF seul)** : `nDCG@5` `{delta_ndcg_vs_none:+.4f}` | `MRR@10` `{delta_mrr_vs_none:+.4f}`
- **vs Reranker initial (zéro-shot)** : `nDCG@5` `{delta_ndcg_vs_base:+.4f}` | `MRR@10` `{delta_mrr_vs_base:+.4f}`

---

## 2. Détails de l'Adaptation CPU (`models/reranker_v1` — L2.4)

- **Modèle de base** : `{tm.get('base_model', 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')}`
- **Stratégie CPU** : gel des couches basses, entraînement des **{tm.get('unfrozen_last_layers', 4)} dernières couches + tête** ({tm.get('trainable_params', 0)/1e6:.2f} M / {tm.get('total_params', 0)/1e6:.2f} M paramètres, soit **{tm.get('trainable_percent', 0):.2f} %**)
- **Jeu d'adaptation (L2.3)** : `{tm.get('train_examples', 1020)}` exemples d'entraînement + `{tm.get('val_examples', 180)}` exemples de validation (**1 200 paires vérifiées** avec hard negatives intra-document)
- **ROC-AUC validation** : `{tm.get('val_roc_auc_before', 0):.4f}` → **`{tm.get('val_roc_auc_after', 0):.4f}`**
- **Durée d'entraînement sur CPU** : `{tm.get('duration_sec', 0):.1f} s`
"""
    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.write_text(md, encoding="utf-8")
    print(f"\nRapport écrit dans : {REPORT_MD_PATH}")


if __name__ == "__main__":
    evaluate_all()

