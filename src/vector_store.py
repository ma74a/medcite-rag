
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import config
from src.medcpt_embeddings import MedCPTEmbeddings
from src.schemas import Chunk


class VectorStore:
    """Manage the medical textbook vector database."""

    def __init__(self):
        self.embedding_model = MedCPTEmbeddings(batch_size=8)

        self.vector_store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=self.embedding_model,
            persist_directory=str(config.CHROMA_DIR),
            collection_metadata={"hnsw:space": "ip"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Store chunks in batches and skip existing IDs."""

        batch_size = config.INGEST_CHUNK_BATCH_SIZE
        newly_stored = 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]

            ids = [chunk.id for chunk in batch]

            existing_ids = set(
                self.vector_store._collection.get(
                    ids=ids,
                    include=[],
                )["ids"]
            )

            new_chunks = [
                chunk for chunk in batch
                if chunk.id not in existing_ids
            ]

            if not new_chunks:
                continue

            documents = [
                Document(
                    page_content=chunk.text,
                    metadata={
                        "source": chunk.source,
                        "chunk_index": chunk.chunk_index,
                    },
                )
                for chunk in new_chunks
            ]

            new_ids = [chunk.id for chunk in new_chunks]

            self.vector_store.add_documents(
                documents=documents,
                ids=new_ids,
            )

            newly_stored += len(new_chunks)

            print(
                f"Processed {min(start + batch_size, len(chunks))}"
                f"/{len(chunks)} chunks | "
                f"Newly stored: {newly_stored}"
            )

        print(f"New chunks stored: {newly_stored}")
        print(f"Total collection count: {self.get_collection_count()}")

    def get_collection_count(self) -> int:
        """Return the number of stored chunks."""
        return self.vector_store._collection.count()
