"""
Fine-Tuning CPU du Reranker Cross-Encoder Multilingue (Étape 2 — L2.4)
Modèle de base : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (117,6 M paramètres, multilingue FR/EN).

Adaptation efficace sur CPU :
  - Gel des embeddings et des 8 premières couches Transformer (couches 0..7).
  - Entraînement uniquement des 4 dernières couches (8..11) + tête de classification (~7,24 M params, ~6,2 %).
  - Évaluation `val_roc_auc` avant et après fine-tuning sur `data/reranker_val.jsonl` (180 exemples).
  - Sauvegarde versionnée dans `models/reranker_v1/` avec `training_metrics.json`.

Exécution :
    python -m src.train_reranker
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_reranker")

BASE_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
TRAIN_FILE = _PROJECT_ROOT / "data" / "reranker_train.jsonl"
VAL_FILE = _PROJECT_ROOT / "data" / "reranker_val.jsonl"
OUTPUT_MODEL_DIR = _PROJECT_ROOT / "models" / "reranker_v1"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class PairDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[str, str, float]:
        r = self.records[idx]
        return str(r["query"]), str(r["passage"]), float(r["label"])


def _freeze_lower_layers(model: torch.nn.Module, unfreeze_last_n: int = 4) -> Tuple[int, int]:
    """Freeze embeddings & lower transformer layers; unfreeze last N layers + classifier head."""
    for p in model.parameters():
        p.requires_grad = False

    # Locate transformer encoder layers (XLMRoberta / MiniLM / BERT)
    base_model = getattr(model, "roberta", None) or getattr(model, "bert", None) or getattr(model, "deberta", None)
    if base_model is not None and hasattr(base_model, "encoder") and hasattr(base_model.encoder, "layer"):
        layers = base_model.encoder.layer
        for layer in layers[-unfreeze_last_n:]:
            for p in layer.parameters():
                p.requires_grad = True

    # Always unfreeze classifier head
    if hasattr(model, "classifier"):
        for p in model.classifier.parameters():
            p.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable_params, total_params


@torch.inference_mode()
def evaluate_roc_auc(
    model: torch.nn.Module,
    tokenizer,
    records: List[Dict[str, Any]],
    device: str = "cpu",
    batch_size: int = 32,
    max_length: int = 192,
) -> float:
    model.eval()
    all_logits: List[float] = []
    all_labels: List[float] = []

    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        queries = [b["query"] for b in batch]
        passages = [b["passage"] for b in batch]
        labels = [float(b["label"]) for b in batch]

        enc = tokenizer(
            queries,
            passages,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits.squeeze(-1).detach().cpu().numpy()
        if logits.ndim == 0:
            all_logits.append(float(logits))
        else:
            all_logits.extend(logits.tolist())
        all_labels.extend(labels)

    probs = 1.0 / (1.0 + np.exp(-np.clip(all_logits, -30, 30)))
    return float(roc_auc_score(all_labels, probs))


def train_reranker(
    base_model_name: str = BASE_RERANKER_MODEL,
    train_path: Path = TRAIN_FILE,
    val_path: Path = VAL_FILE,
    output_dir: Path = OUTPUT_MODEL_DIR,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 3e-5,
    max_length: int = 160,
    unfreeze_last_n: int = 4,
) -> Dict[str, Any]:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Chargement du Cross-Encoder de base '{base_model_name}' sur {device}...")

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=1)
    model.to(device)

    trainable_params, total_params = _freeze_lower_layers(model, unfreeze_last_n=unfreeze_last_n)
    trainable_pct = 100.0 * trainable_params / max(total_params, 1)
    logger.info(
        f"Paramètres entraînables : {trainable_params / 1e6:.2f} M / {total_params / 1e6:.2f} M "
        f"({trainable_pct:.2f} %, {unfreeze_last_n} dernières couches + tête)."
    )

    train_records = _load_jsonl(train_path)
    val_records = _load_jsonl(val_path)
    logger.info(f"Dataset chargé : train={len(train_records)} paires, val={len(val_records)} paires.")

    val_auc_before = evaluate_roc_auc(model, tokenizer, val_records, device=device, max_length=max_length)
    logger.info(f"[Avant fine-tuning] val_roc_auc = {val_auc_before:.4f}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def _collate(batch):
        qs = [x[0] for x in batch]
        ps = [x[1] for x in batch]
        ys = torch.tensor([x[2] for x in batch], dtype=torch.float32)
        enc = tokenizer(qs, ps, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return enc, ys

    loader = DataLoader(PairDataset(train_records), batch_size=batch_size, shuffle=True, collate_fn=_collate)

    epoch_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        ep_t0 = time.time()

        for enc, labels in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1
            if steps % 20 == 0 or steps == len(loader):
                logger.info(f"  Epoch {epoch}/{epochs} | step {steps}/{len(loader)} | loss={running_loss/steps:.4f}")

        val_auc = evaluate_roc_auc(model, tokenizer, val_records, device=device, max_length=max_length)
        ep_sec = time.time() - ep_t0
        logger.info(f"[Epoch {epoch}] avg_loss={running_loss/max(steps,1):.4f} | val_roc_auc={val_auc:.4f} | {ep_sec:.1f}s")
        epoch_history.append({
            "epoch": epoch,
            "avg_loss": round(running_loss / max(steps, 1), 4),
            "val_roc_auc": round(val_auc, 4),
            "duration_sec": round(ep_sec, 1),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    duration_total = time.time() - t0
    metrics = {
        "model_version": "reranker_v1",
        "base_model": base_model_name,
        "device": device,
        "unfrozen_last_layers": unfreeze_last_n,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": round(trainable_pct, 2),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "epochs": epochs,
        "val_roc_auc_before": round(val_auc_before, 4),
        "val_roc_auc_after": epoch_history[-1]["val_roc_auc"] if epoch_history else round(val_auc_before, 4),
        "duration_sec": round(duration_total, 1),
        "epoch_history": epoch_history,
    }
    with open(output_dir / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logger.info(
        f"Fine-tuning terminé en {duration_total:.1f}s ! "
        f"val_roc_auc : {metrics['val_roc_auc_before']:.4f} -> {metrics['val_roc_auc_after']:.4f}. "
        f"Modèle sauvegardé dans {output_dir}"
    )
    return metrics


if __name__ == "__main__":
    train_reranker()

