
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

from src.config import config
from src.medcpt_embeddings import MedCPTEmbeddings
from src.schemas import Chunk


class VectorStore:
    """Manage the medical textbook FAISS vector index."""

    def __init__(self, index_dir: Path | None = None):
        self.embedding_model = MedCPTEmbeddings(batch_size=8)

        self.index_dir = Path(index_dir) if index_dir else config.FAISS_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.vector_store = None

        index_file = self.index_dir / "index.faiss"
        metadata_file = self.index_dir / "index.pkl"

        if index_file.exists() and metadata_file.exists():
            self.vector_store = FAISS.load_local(
                folder_path=str(self.index_dir),
                embeddings=self.embedding_model,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
                allow_dangerous_deserialization=True,
            )

            print("Loaded existing FAISS index.")

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Add chunks to FAISS in batches and persist progress."""

        batch_size = config.INGEST_CHUNK_BATCH_SIZE
        newly_stored = 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]

            # Skip chunks that are already indexed.
            existing_ids = (
                set(self.vector_store.index_to_docstore_id.values())
                if self.vector_store is not None
                else set()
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
                        "id": chunk.id,
                        "source": chunk.source,
                        "chunk_index": chunk.chunk_index,
                    },
                )
                for chunk in new_chunks
            ]

            ids = [chunk.id for chunk in new_chunks]

            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(
                    documents=documents,
                    embedding=self.embedding_model,
                    ids=ids,
                    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
                )
            else:
                self.vector_store.add_documents(
                    documents=documents,
                    ids=ids,
                )

            newly_stored += len(new_chunks)

            # Save after every batch to preserve progress.
            self.vector_store.save_local(str(self.index_dir))

            print(
                f"Processed {min(start + batch_size, len(chunks))}"
                f"/{len(chunks)} chunks | "
                f"Newly stored: {newly_stored}"
            )

        print(f"New chunks stored: {newly_stored}")
        print(f"Total indexed chunks: {self.get_collection_count()}")

    def get_collection_count(self) -> int:
        """Return the number of indexed chunks."""

        if self.vector_store is None:
            return 0

        return self.vector_store.index.ntotal
