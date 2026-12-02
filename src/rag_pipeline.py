
from src.bm25_store import BM25Store
from src.generator import Generator
from src.retriever import HybridRetriever
from src.schemas import Citation, RAGResponse
from src.vector_store import VectorStore


class RAGPipeline:
    """Coordinate hybrid retrieval and grounded answer generation."""

    def __init__(self):
        self.vector_store = VectorStore()
        self.bm25_store = BM25Store()

        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_store=self.bm25_store,
            semantic_top_k=10,
            bm25_top_k=10,
            final_top_k=4,
        )

        self.generator = Generator()

    def ask(self, question: str) -> RAGResponse:
        """Retrieve evidence and generate a grounded answer."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        # 1. Retrieve relevant chunks
        chunks = self.retriever.retrieve(question)

        # 2. Handle empty retrieval
        if not chunks:
            return RAGResponse(
                question=question,
                answer=self.generator.REFUSAL_MESSAGE,
                citations=[],
                retrieved_chunks=0,
                refused=True,
            )

        # 3. Generate answer using retrieved context
        answer = self.generator.generate(
            question=question,
            context_chunks=chunks,
        )

        # 4. Determine whether the generator refused
        refused = answer == self.generator.REFUSAL_MESSAGE

        # 5. Prepare citations from retrieved chunks
        citations = []

        if not refused:
            citations = [
                Citation(
                    chunk_id=chunk["id"],
                    source=chunk["source"],
                )
                for chunk in chunks
            ]

        # 6. Return structured response
        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            retrieved_chunks=len(chunks),
            refused=refused,
        )

    def close(self):
        """Release database resources."""

        self.bm25_store.close()
