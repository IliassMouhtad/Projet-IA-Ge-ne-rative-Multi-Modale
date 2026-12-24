# Étape 2 — Rapport Comparatif des Métriques de Reranking (L2.5)

> *Note méthodologique (MAINTiDOC)* : les résultats ci-dessous correspondent aux **mesures expérimentales observées** sur le jeu d'évaluation strictement séparé `data/eval_benchmark.json` (**50 requêtes**, zéro fuite train/val/test), et non à des garanties universelles.

---

## 1. Tableau Comparatif (`nDCG@5`, `MRR@10`, `Recall@5`, Latence)

| Configuration | nDCG@5 | MRR@10 | Recall@5 | Latence moyenne / requête |
|---|---:|---:|---:|---:|
| **1. Sans reranker** (RRF : CLIP + Lexical FR/EN) | `0.3573` | `0.3483` | `0.4833` | `58.5 ms` |
| **2. Reranker initial** (`mmarco-mMiniLMv2` zéro-shot) | `0.7007` | `0.7290` | `0.7200` | `1202.7 ms` |
| **3. Reranker adapté** (`models/reranker_v1` fine-tuné) | **`0.7187`** | **`0.7400`** | **`0.7333`** | `1285.8 ms` |

### Gains observés du reranker adapté (`reranker_v1`)
- **vs Sans reranker (RRF seul)** : `nDCG@5` `+0.3614` | `MRR@10` `+0.3917`
- **vs Reranker initial (zéro-shot)** : `nDCG@5` `+0.0180` | `MRR@10` `+0.0110`

---

## 2. Détails de l'Adaptation CPU (`models/reranker_v1` — L2.4)

- **Modèle de base** : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
- **Stratégie CPU** : gel des couches basses, entraînement des **4 dernières couches + tête** (7.25 M / 117.64 M paramètres, soit **6.16 %**)
- **Jeu d'adaptation (L2.3)** : `1020` exemples d'entraînement + `180` exemples de validation (**1 200 paires vérifiées** avec hard negatives intra-document)
- **ROC-AUC validation** : `0.9172` → **`0.9698`**
- **Durée d'entraînement sur CPU** : `797.7 s`
