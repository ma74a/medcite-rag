from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pathlib import Path

from src.config import config

class DocumentLoader:
    """Load PDF textbooks into LangChain Document objects."""

    def __init__(self, documents_dir: Path = config.DOCUMENTS_DIR):
        self.documents_dir = documents_dir

    def load_documents(self):
        txt_files = sorted(self.documents_dir.rglob("*.txt"))

        if not txt_files:
            raise FileNotFoundError(
                f"No TXT files found in {self.documents_dir}"
            )

        documents = []
        for txt_file in txt_files:
            text = txt_file.read_text(encoding="utf-8")
            if not text.strip():
                print(f"Skipping empty file: {txt_file.name}")
                continue

            document = Document(
                page_content=text,
                metadata={
                    "file_name": txt_file.name,
                },
            )
            # print(str(txt_file.relative_to(self.documents_dir)))
            # print(txt_file.name)
            documents.append(document)

            print(f"Loaded: {txt_file.name} ({len(text)} characters)")

        print(f"\nTotal TXT files: {len(txt_files)}")
        print(f"Total documents: {len(documents)}")

        return documents







# if __name__ == "__main__":
#     doc = DocumentLoader()
#     doc.load_documents()