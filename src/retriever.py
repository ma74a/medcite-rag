
from src.bm25_store import BM25Store
from src.vector_store import VectorStore


class HybridRetriever:
    """Combine semantic and BM25 retrieval using RRF."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        semantic_top_k: int = 10,
        bm25_top_k: int = 10,
        final_top_k: int = 4,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        self.vector_store = vector_store
        self.bm25_store = bm25_store

        self.semantic_top_k = semantic_top_k
        self.bm25_top_k = bm25_top_k
        self.final_top_k = final_top_k

        self.rrf_k = rrf_k
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight

    def retrieve(self, query: str) -> list[dict]:
        """Retrieve and fuse semantic and BM25 results."""

        # 1. Semantic retrieval
        semantic_results = (
            self.vector_store.vector_store.similarity_search(
                query,
                k=self.semantic_top_k,
            )
        )

        # 2. BM25 retrieval
        bm25_results = self.bm25_store.search(
            query,
            top_k=self.bm25_top_k,
        )

        # 3. Calculate RRF scores
        fused_results = {}

        for rank, document in enumerate(semantic_results, start=1):
            chunk_id = document.metadata["id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    "id": chunk_id,
                    "source": document.metadata["source"],
                    "chunk_index": document.metadata["chunk_index"],
                    "text": document.page_content,
                    "score": 0.0,
                }

            fused_results[chunk_id]["score"] += (
                self.semantic_weight / (self.rrf_k + rank)
            )

        for rank, document in enumerate(bm25_results, start=1):
            chunk_id = document["id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    "id": chunk_id,
                    "source": document["source"],
                    "chunk_index": document["chunk_index"],
                    "text": document["text"],
                    "score": 0.0,
                }

            fused_results[chunk_id]["score"] += (
                self.bm25_weight / (self.rrf_k + rank)
            )

        # 4. Sort by fused score
        ranked_results = sorted(
            fused_results.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        return ranked_results[:self.final_top_k]
