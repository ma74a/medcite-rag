import os
import time
import psutil

from src.vector_store import VectorStore


def get_memory_mb() -> float:
    """Return current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024**2)


def benchmark_retrieval(
    vector_store: VectorStore,
    query: str,
    top_k: int = 4,
    iterations: int = 20,
):
    # Warm-up: load models and initialize any lazy operations.
    vector_store.vector_store.similarity_search(query, k=top_k)

    latencies = []

    for _ in range(iterations):
        start = time.perf_counter()

        results = vector_store.vector_store.similarity_search(
            query,
            k=top_k,
        )

        elapsed = time.perf_counter() - start
        latencies.append(elapsed * 1000)

    latencies.sort()

    avg_latency = sum(latencies) / len(latencies)
    p95_latency = latencies[int(0.95 * (len(latencies) - 1))]

    print("\n--- Retrieval Benchmark ---")
    print(f"Top K: {top_k}")
    print(f"Iterations: {iterations}")
    print(f"Average latency: {avg_latency:.2f} ms")
    print(f"P95 latency: {p95_latency:.2f} ms")
    print(f"Last retrieved documents: {len(results)}")


def main():
    print(f"Initial RAM usage: {get_memory_mb():.2f} MB")

    vector_store = VectorStore()

    if vector_store.vector_store is None:
        raise RuntimeError("FAISS index is empty. Build it first.")

    index = vector_store.vector_store

    print("\n--- Index Information ---")
    print(f"Number of vectors: {index.index.ntotal}")
    print(f"Vector dimensions: {index.index.d}")

    print(f"\nRAM after loading: {get_memory_mb():.2f} MB")

    index_path = index.index_path if hasattr(index, "index_path") else None

    benchmark_retrieval(
        vector_store,
        query="What are the causes and symptoms of diabetes mellitus?",
    )


if __name__ == "__main__":
    main()