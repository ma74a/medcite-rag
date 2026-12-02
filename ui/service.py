"""Backend service for the MedCite local web UI."""

from __future__ import annotations

import pickle
import threading
import time
from pathlib import Path
from typing import Any

from src.bm25_store import BM25Store
from src.config import config
from src.generator import Generator
from src.retriever import HybridRetriever
from src.vector_store import VectorStore


RETRIEVAL_MODES = ("hybrid", "bm25", "semantic")


def read_faiss_count(index_dir: Path) -> int:
    """Read the FAISS doc count, tolerating a concurrent index save."""

    metadata_file = index_dir / "index.pkl"
    index_file = index_dir / "index.faiss"

    if not metadata_file.exists() or not index_file.exists():
        return 0

    for _ in range(3):
        try:
            with metadata_file.open("rb") as handle:
                _, mapping = pickle.load(handle)
            return len(mapping)
        except Exception:  # noqa: BLE001 - build may be mid-write
            time.sleep(0.5)

    return 0


class RAGService:
    """Lazily load the retrieval and generation stack for the UI.

    Components load on first use so the server starts instantly and a
    BM25-only request does not pay for the MedCPT models.
    """

    def __init__(self, index_dir: Path | None = None):
        self.index_dir = Path(index_dir) if index_dir else config.FAISS_DIR

        self._bm25: BM25Store | None = None
        self._vector_store: VectorStore | None = None
        self._retriever: HybridRetriever | None = None
        self._generator: Generator | None = None
        self._lock = threading.Lock()

    @property
    def bm25(self) -> BM25Store:
        if self._bm25 is None:
            self._bm25 = BM25Store()
        return self._bm25

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            store = VectorStore(index_dir=self.index_dir)

            if store.vector_store is None:
                raise RuntimeError(
                    f"No FAISS index found in {self.index_dir}. "
                    "Use BM25 retrieval or run build_index.py first."
                )

            self._vector_store = store

        return self._vector_store

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(
                vector_store=self.vector_store,
                bm25_store=self.bm25,
                semantic_top_k=10,
                bm25_top_k=10,
                final_top_k=config.TOP_K,
            )
        return self._retriever

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = Generator()
        return self._generator

    def status(self) -> dict[str, Any]:
        faiss_count = read_faiss_count(self.index_dir)

        with self._lock:
            bm25_count = self.bm25.get_count()

        return {
            "model": config.LLM_MODEL,
            "default_top_k": config.TOP_K,
            "retrieval_modes": list(RETRIEVAL_MODES),
            "index": {
                "index_dir": str(self.index_dir),
                "faiss_vectors": faiss_count,
                "bm25_chunks": bm25_count,
                "faiss_partial": (
                    faiss_count > 0 and faiss_count < bm25_count
                ),
                "faiss_ready": faiss_count > 0,
            },
        }

    def _retrieve(
        self,
        question: str,
        retrieval: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if retrieval == "bm25":
            raw_chunks = self.bm25.search(question, top_k=top_k)

        elif retrieval == "semantic":
            documents = self.vector_store.vector_store.similarity_search(
                question, k=top_k
            )
            raw_chunks = [
                {
                    "id": document.metadata["id"],
                    "source": document.metadata["source"],
                    "chunk_index": document.metadata["chunk_index"],
                    "text": document.page_content,
                    "score": None,
                }
                for document in documents
            ]

        else:
            self.retriever.final_top_k = top_k
            raw_chunks = self.retriever.retrieve(question)

        chunks = []

        for chunk in raw_chunks:
            score = chunk.get("score")

            try:
                score = float(score) if score is not None else None
            except (TypeError, ValueError):
                score = None

            chunks.append(
                {
                    "id": chunk.get("id"),
                    "source": chunk.get("source"),
                    "chunk_index": chunk.get("chunk_index"),
                    "text": chunk.get("text", ""),
                    "score": score,
                }
            )

        return chunks

    def ask(
        self,
        question: str,
        retrieval: str = "hybrid",
        top_k: int | None = None,
    ) -> dict[str, Any]:
        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if retrieval not in RETRIEVAL_MODES:
            raise ValueError(
                f"Unknown retrieval mode: {retrieval}. "
                f"Choose one of {', '.join(RETRIEVAL_MODES)}."
            )

        top_k = int(top_k or config.TOP_K)

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        with self._lock:
            retrieval_started = time.perf_counter()
            chunks = self._retrieve(question, retrieval, top_k)
            retrieval_elapsed = time.perf_counter() - retrieval_started

            generation_started = time.perf_counter()

            if chunks:
                answer = self.generator.generate(question, chunks)
            else:
                answer = self.generator.REFUSAL_MESSAGE

            generation_elapsed = time.perf_counter() - generation_started

        refused = answer == self.generator.REFUSAL_MESSAGE

        return {
            "question": question,
            "answer": answer,
            "refused": refused,
            "retrieval": retrieval,
            "top_k": top_k,
            "citations": (
                []
                if refused
                else [
                    {"chunk_id": chunk["id"], "source": chunk["source"]}
                    for chunk in chunks
                ]
            ),
            "chunks": chunks,
            "timings": {
                "retrieval_s": round(retrieval_elapsed, 3),
                "generation_s": round(generation_elapsed, 3),
                "total_s": round(retrieval_elapsed + generation_elapsed, 3),
            },
        }

    def reload_index(self) -> dict[str, Any]:
        """Drop the cached FAISS index so the next request reloads it."""

        with self._lock:
            self._vector_store = None
            self._retriever = None

        return self.status()

    def close(self) -> None:
        if self._bm25 is not None:
            self._bm25.close()
            self._bm25 = None
