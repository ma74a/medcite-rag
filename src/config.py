import os
from pathlib import Path

from dotenv import load_dotenv


# Load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Central configuration for the Medical RAG project."""

    # Paths
    BASE_DIR = BASE_DIR
    DOCUMENTS_DIR = BASE_DIR / "dataset" / "textbooks" / "en"
    EVALUATION_DATA_DIR = BASE_DIR / "dataset" / "questions" / "US"
    FAISS_DIR = BASE_DIR / "faiss_db"
    BM25_DB_PATH = BASE_DIR / "bm25_db" / "medical_chunks.db"

    # API
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # Used by the legacy Gemini embedding implementation.
    EMBEDDING_MODEL = "gemini-embedding-001"

    # Ingestion: persist progress every N chunks so a failed run can resume.
    INGEST_CHUNK_BATCH_SIZE = int(os.getenv("INGEST_CHUNK_BATCH_SIZE", "500"))

    # Text splitting
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    # Retrieval
    TOP_K = 4


# Shared configuration instance
config = Config()
