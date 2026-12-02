
import torch
from transformers import AutoModel, AutoTokenizer
from langchain_core.embeddings import Embeddings


class MedCPTEmbeddings(Embeddings):
    """Local medical embeddings using the MedCPT dual-encoder."""

    ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
    QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"

    def __init__(
        self,
        batch_size: int = 8,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.batch_size = batch_size

        # Article encoder
        self.article_tokenizer = AutoTokenizer.from_pretrained(
            self.ARTICLE_MODEL
        )
        self.article_model = AutoModel.from_pretrained(
            self.ARTICLE_MODEL
        ).to(self.device)

        # Query encoder
        self.query_tokenizer = AutoTokenizer.from_pretrained(
            self.QUERY_MODEL
        )
        self.query_model = AutoModel.from_pretrained(
            self.QUERY_MODEL
        ).to(self.device)

        self.article_model.eval()
        self.query_model.eval()

    def _encode(
        self,
        texts: list[str],
        tokenizer,
        model,
        max_length: int,
        is_article: bool = False,
    ) -> list[list[float]]:

        embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            # MedCPT Article Encoder accepts title and article text.
            if is_article:
                inputs = [["", text] for text in batch]
            else:
                inputs = batch

            encoded = tokenizer(
                inputs,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(self.device)
                for key, value in encoded.items()
            }

            with torch.inference_mode():
                outputs = model(**encoded)

                # Use the CLS token representation.
                vectors = outputs.last_hidden_state[:, 0, :]

            embeddings.extend(vectors.cpu().tolist())

        return embeddings

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Embed textbook chunks using the Article Encoder."""

        return self._encode(
            texts=texts,
            tokenizer=self.article_tokenizer,
            model=self.article_model,
            max_length=512,
            is_article=True,
        )

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question using the Query Encoder."""

        return self._encode(
            texts=[text],
            tokenizer=self.query_tokenizer,
            model=self.query_model,
            max_length=64,
        )[0]


if __name__ == "__main__":
    embedding_model = MedCPTEmbeddings(batch_size=4)

    texts = [
        "The heart pumps blood throughout the human body.",
        "The liver plays an important role in metabolism.",
    ]

    document_vectors = embedding_model.embed_documents(texts)

    query_vector = embedding_model.embed_query(
        "What is the function of the heart?"
    )
    print("Document vectors:", len(document_vectors))
    print("Document dimensions:", len(document_vectors[0]))
    print("Query dimensions:", len(query_vector))

    print("Same dimensions:",
        len(document_vectors[0]) == len(query_vector))