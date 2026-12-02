
from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.vector_store import VectorStore
from src.bm25_store import BM25Store


def main():
    # 1. Load textbooks
    print("\nLoading textbooks...")
    documents = DocumentLoader().load_documents()

    # 2. Split documents into chunks
    print("\nSplitting textbooks...")
    chunks = TextSplitter().split_documents(documents)

    # 3. Build FAISS index
    print("\nBuilding FAISS index...")
    vector_store = VectorStore()
    vector_store.add_chunks(chunks)

    # 4. Build BM25 index
    print("\nBuilding BM25 index...")
    bm25_store = BM25Store()
    bm25_store.add_chunks(chunks)

    # 5. Display index statistics
    print("\n--- Index Statistics ---")
    print(f"Total chunks: {len(chunks)}")
    print(f"FAISS vectors: {vector_store.vector_store.index.ntotal}")
    print(f"BM25 chunks: {bm25_store.get_count()}")

    bm25_store.close()

    print("\nIndex building completed!")


if __name__ == "__main__":
    main()
