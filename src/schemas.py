
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A text chunk extracted from a medical textbook."""

    id: str
    source: str
    text: str
    chunk_index: int=Field(ge=0)


class Question(BaseModel):
    """An evaluation question."""

    id: str
    question: str
    expected_answer: str | None = None
    source: str | None = None


class Citation(BaseModel):
    chunk_id: str
    source: str


class RAGResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: int = 0
    refused: bool = False

