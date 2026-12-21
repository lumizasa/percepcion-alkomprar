"""Índice vectorial (ChromaDB) con embeddings generados localmente por Ollama."""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb
import pandas as pd

from ..chatbot.llm import OllamaClient

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, path: Path, collection: str, llm: OllamaClient) -> None:
        self._client = chromadb.PersistentClient(path=str(path))
        self._name = collection
        self._llm = llm
        self.collection = self._client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def rebuild(self, df: pd.DataFrame, batch_size: int = 64) -> None:
        self._client.delete_collection(self._name)
        self.collection = self._client.get_or_create_collection(self._name, metadata={"hnsw:space": "cosine"})
        for i in range(0, len(df), batch_size):
            chunk = df.iloc[i:i + batch_size]
            docs = chunk["text"].tolist()
            self.collection.add(
                ids=chunk["id"].tolist(),
                documents=docs,
                embeddings=self._llm.embed(docs),
                metadatas=[{"mes": int(r.mes), "temporada": int(r.temporada), "fuente": r.source,
                            "sentimiento": r.sentimiento, "tipo": getattr(r, "tipo", "opinion_cliente")}
                           for r in chunk.itertuples()],
            )
            logger.info("Indexados %d/%d", min(i + batch_size, len(df)), len(df))

    def search(self, query: str, k: int, months: list[int] | None = None,
               sentiment: str | None = None, exclude_marca: bool = False) -> list[tuple[str, float]]:
        filters: list[dict] = []
        if exclude_marca:
            filters.append({"tipo": {"$ne": "marca"}})
        if months:
            filters.append({"mes": {"$in": months}})
        if sentiment:
            filters.append({"sentimiento": sentiment})
        where = None if not filters else filters[0] if len(filters) == 1 else {"$and": filters}
        res = self.collection.query(query_embeddings=self._llm.embed([query]), n_results=k, where=where)
        return list(zip(res["ids"][0], [1 - d for d in res["distances"][0]], strict=True))
