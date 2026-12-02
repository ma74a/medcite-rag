
import re
from typing import Any

from google import genai
from google.genai import types

from src.config import config


class MCQEvaluator:
    """Evaluate closed-book and retrieval-augmented MCQ answering."""

    REFUSAL_TOKEN = "REFUSE"

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.client = genai.Client(
            api_key=config.GEMINI_API_KEY
        )
        self.model = config.LLM_MODEL

    @staticmethod
    def format_options(options: dict) -> str:
        return "\n".join(
            f"{letter}. {text}"
            for letter, text in options.items()
        )

    @staticmethod
    def extract_chunks(retrieved: list[Any]) -> list[dict]:
        """Normalize retrieved LangChain Documents or dictionaries."""

        chunks = []

        for item in retrieved:
            if isinstance(item, dict):
                metadata = item
                text = item.get("text", item.get("page_content", ""))
                chunk_id = item.get("id", item.get("chunk_id", ""))
                source = item.get("source", "Unknown")

            else:
                metadata = item.metadata
                text = item.page_content
                chunk_id = metadata.get("id", "")
                source = metadata.get("source", "Unknown")

            if not text:
                continue

            chunks.append({
                "id": chunk_id,
                "source": source,
                "text": text,
            })

        return chunks

    def build_prompt(
        self,
        question: dict,
        context_chunks: list[dict] | None = None,
    ) -> str:
        options = self.format_options(question["options"])

        if context_chunks is None:
            return f"""
You are answering a medical knowledge multiple-choice question.

Use your existing knowledge to select the best answer.
Do not provide a long explanation.

Question:
{question["question"]}

Options:
{options}

Return exactly one option letter: {", ".join(question["options"].keys())}.
Return no additional text.
"""

        context = "\n\n".join(
            f"""
[Chunk ID: {chunk["id"]}]
[Source: {chunk["source"]}]
{chunk["text"]}
"""
            for chunk in context_chunks
        )

        return f"""
You are a grounded medical knowledge assistant.

Answer the question using ONLY the provided textbook passages.
Do not use your internal medical knowledge to fill missing information.

If the passages do not provide enough evidence to select an answer,
return exactly: REFUSE

Question:
{question["question"]}

Options:
{options}

Retrieved textbook passages:
{context}

Instructions:
- Select the best-supported option.
- Do not guess.
- Return exactly one option letter if the evidence supports an answer.
- Otherwise return exactly: REFUSE
- Do not include explanations or additional text.
"""

    def ask_model(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
            ),
        )

        return (response.text or "").strip()

    @staticmethod
    def parse_prediction(
        response: str,
        valid_options: list[str],
    ) -> tuple[str | None, bool]:
        """Extract an option letter or identify a refusal."""

        text = response.strip().upper()

        if text == "REFUSE" or "REFUSE" in text:
            return None, True

        match = re.search(
            r"(?<![A-Z])(" + "|".join(valid_options) + r")(?![A-Z])",
            text,
        )

        if match:
            return match.group(1), False

        return None, False

    def retrieve(self, question: str) -> list[dict]:
        """Retrieve textbook chunks using the existing hybrid retriever."""

        # This assumes your RAGPipeline exposes its HybridRetriever
        # as self.retriever and that it has a retrieve() method.
        retrieved = self.pipeline.retriever.retrieve(question)

        return self.extract_chunks(retrieved)

    def evaluate_question(self, question: dict) -> dict:
        """Run both closed-book and RAG experiments for one question."""

        valid_options = list(question["options"].keys())

        # Experiment 1: Closed-book baseline
        baseline_prompt = self.build_prompt(question)
        baseline_raw = self.ask_model(baseline_prompt)

        baseline_prediction, baseline_refused = (
            self.parse_prediction(baseline_raw, valid_options)
        )

        # Experiment 2: RAG
        chunks = self.retrieve(question["question"])

        if chunks:
            rag_prompt = self.build_prompt(question, chunks)
            rag_raw = self.ask_model(rag_prompt)

            rag_prediction, rag_refused = (
                self.parse_prediction(rag_raw, valid_options)
            )
        else:
            rag_raw = self.REFUSAL_TOKEN
            rag_prediction = None
            rag_refused = True

        return {
            "id": question["id"],
            "question": question["question"],
            "correct_option": question["correct_option"],
            "reference_answer": question["reference_answer"],

            "baseline": {
                "raw_response": baseline_raw,
                "predicted_option": baseline_prediction,
                "refused": baseline_refused,
                "correct": (
                    baseline_prediction == question["correct_option"]
                ),
            },

            "rag": {
                "raw_response": rag_raw,
                "predicted_option": rag_prediction,
                "refused": rag_refused,
                "correct": (
                    rag_prediction == question["correct_option"]
                ),
                "retrieved_chunks": chunks,
            },
        }
