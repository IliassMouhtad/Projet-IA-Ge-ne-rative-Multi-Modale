import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from llama_index.vector_stores.postgres import PGVectorStore
from src.config import (
    DB_HOST,
    DB_PORT,
    DB_NAME,
    DB_USER,
    DB_PASSWORD,
    EMBEDDING_DIM,
    LOCAL_VECTOR_DB_PATH,
    PG_TABLE_NAME,
)

logger = logging.getLogger(__name__)


class LocalSQLiteVectorStore:
    """
    Zero-Docker local vector store backed by SQLite + NumPy cosine similarity.
    Stores 512-dim CLIP embeddings and node metadata on disk.
    """

    def __init__(
        self,
        db_path: str | Path = LOCAL_VECTOR_DB_PATH,
        table_name: str = PG_TABLE_NAME,
    ):
        self.db_path = Path(db_path)
        self.table_name = f"data_{table_name}"
        self._ensure_table()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(str(self.db_path))

    def _ensure_table(self):
        with self._connect() as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    id TEXT PRIMARY KEY,
                    text TEXT,
                    metadata_ TEXT,
                    embedding BLOB NOT NULL
                )
                """
            )
            conn.commit()

    def count_doc_hash(self, doc_hash: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                f"SELECT COUNT(*) FROM {self.table_name} WHERE json_extract(metadata_, '$.doc_hash') = ?",
                (doc_hash,),
            )
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def delete_doc_hash(self, doc_hash: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                f"DELETE FROM {self.table_name} WHERE json_extract(metadata_, '$.doc_hash') = ?",
                (doc_hash,),
            )
            conn.commit()
            return cur.rowcount

    def upsert_nodes(self, nodes: List[Any]) -> int:
        rows = []
        for node in nodes:
            emb = getattr(node, "embedding", None)
            if emb is None:
                continue
            vec_bytes = np.asarray(emb, dtype=np.float32).tobytes()
            meta_json = json.dumps(node.metadata or {}, ensure_ascii=False)
            rows.append((node.node_id, node.get_content(), meta_json, vec_bytes))

        with self._connect() as conn:
            conn.executemany(
                f"""
                INSERT OR REPLACE INTO {self.table_name} (id, text, metadata_, embedding)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        logger.info(f"Stored {len(rows)} multimodal nodes into local SQLite table '{self.table_name}' ({self.db_path}).")
        return len(rows)

    def query_by_embedding(self, query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, text, metadata_, embedding FROM {self.table_name}"
            ).fetchall()

        if not rows:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []
        q_vec = q_vec / q_norm

        matrix = np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        scores = (matrix / norms) @ q_vec

        top_indices = np.argsort(scores)[::-1][:top_k]
        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            node_id, text, meta_raw, _ = rows[int(idx)]
            meta = json.loads(meta_raw) if meta_raw else {}
            results.append({
                "node_id": node_id,
                "score": float(scores[int(idx)]),
                "type": meta.get("type", "unknown"),
                "page": meta.get("page"),
                "doc_name": meta.get("doc_name"),
                "metadata": meta,
                "text": text or "",
                "image_path": meta.get("image_path"),
                "caption": meta.get("caption"),
            })
        return results


def get_local_vector_store(table_name: str = PG_TABLE_NAME) -> LocalSQLiteVectorStore:
    """Initialize and return the local SQLite+NumPy vector store."""
    return LocalSQLiteVectorStore(db_path=LOCAL_VECTOR_DB_PATH, table_name=table_name)

def ensure_database_exists():
    """Ensure that the target database exists in PostgreSQL."""
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASSWORD,
            dbname="postgres",
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cur = conn.cursor()
        cur.execute(f"SELECT 1 FROM pg_database WHERE datname = '{DB_NAME}'")
        exists = cur.fetchone()
        if not exists:
            logger.info(f"Database '{DB_NAME}' not found. Creating database...")
            cur.execute(f'CREATE DATABASE "{DB_NAME}"')
            logger.info(f"Database '{DB_NAME}' created.")
        cur.close()
        conn.close()
    except Exception as e:
        logger.warning(f"Database existence check/creation warning: {e}")

def get_vector_store(table_name: str = PG_TABLE_NAME) -> PGVectorStore:
    """Initialize and return the PGVectorStore."""
    ensure_database_exists()
    
    logger.info(f"Connecting to PGVectorStore (table: {table_name}, dim: {EMBEDDING_DIM})...")
    vector_store = PGVectorStore.from_params(
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        table_name=table_name,
        embed_dim=EMBEDDING_DIM,
    )
    logger.info("PGVectorStore initialized successfully.")
    return vector_store
