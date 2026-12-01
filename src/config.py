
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
    DATASET_DIR = BASE_DIR / "dataset"

    DOCUMENTS_DIR = Path(
        "/home/etman/etman/medcite-rag/dataset/textbooks/en"
    )

    EVALUATION_DATA_DIR = Path(
        "/home/etman/etman/medcite-rag/dataset/questions/US"
    )

    CHROMA_DIR = BASE_DIR / "chroma_db"

    # API
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # Embeddings
    EMBEDDING_MODEL = "models/gemini-embedding-001"

    # Text splitting
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    # Retrieval
    TOP_K = 4
    COLLECTION_NAME = "medical_textbooks"

    @classmethod
    def validate(cls):
        """Validate required configuration and dataset paths."""

        if not cls.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing from .env")

        if not cls.DOCUMENTS_DIR.exists():
            raise FileNotFoundError(
                f"Textbooks directory not found: {cls.DOCUMENTS_DIR}"
            )

        if not cls.EVALUATION_DATA_DIR.exists():
            raise FileNotFoundError(
                f"Evaluation directory not found: {cls.EVALUATION_DATA_DIR}"
            )

        cls.CHROMA_DIR.mkdir(parents=True, exist_ok=True)


# Shared configuration instance
config = Config()
