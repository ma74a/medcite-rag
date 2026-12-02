from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import config


class EmbeddingModel:
    """Generate embeddings using Google's Gemini embedding model."""

    def __init__(self):
        self.model = GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            google_api_key=config.GEMINI_API_KEY,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Convert multiple text chunks into embedding vectors."""
        return self.model.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Convert a user query into an embedding vector."""
        return self.model.embed_query(text)