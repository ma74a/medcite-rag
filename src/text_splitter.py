from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import config
from src.schemas import Chunk


class TextSplitter:
    """Split documents into chunks and convert them to Chunk objects."""
    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def split_documents(
        self,
        documents: list[Document]
    ) -> list[Chunk]:

        document_chunks = self.splitter.split_documents(documents)

        chunks = []
        # Track chunk position separately for each source document.
        source_counters = {}
        for document in document_chunks:
            source = document.metadata["file_name"]
            chunk_index = source_counters.get(source, 0)
            source_counters[source] = chunk_index + 1
            chunk = Chunk(
                id=f"{source}_{chunk_index}",
                source=source,
                chunk_index=chunk_index,
                text=document.page_content,
            )

            chunks.append(chunk)

        print(f"Original documents: {len(documents)}")
        print(f"Generated chunks: {len(chunks)}")

        return chunks