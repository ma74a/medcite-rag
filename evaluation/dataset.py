
import json
import random
from pathlib import Path
from typing import Any


def normalize_question(item: dict[str, Any], line_number: int) -> dict:
    """Normalize one USMLE question into a consistent evaluation format."""

    options = item.get("options", {})
    answer_idx = item.get("answer_idx")
    answer = item.get("answer")

    # Prefer answer_idx when available.
    if answer_idx and answer_idx in options:
        correct_option = answer_idx
        reference_answer = options[answer_idx]

    # Some datasets store the correct option letter in "answer".
    elif isinstance(answer, str) and answer.strip().upper() in options:
        correct_option = answer.strip().upper()
        reference_answer = options[correct_option]

    else:
        raise ValueError(
            f"Could not determine correct option at line {line_number}"
        )

    if not item.get("question") or not options:
        raise ValueError(f"Missing question or options at line {line_number}")

    return {
        "id": f"test-{line_number:06d}",
        "question": item["question"].strip(),
        "options": options,
        "correct_option": correct_option,
        "reference_answer": reference_answer,
        "category": item.get("meta_info", "unknown"),
    }


def load_questions(path: Path) -> list[dict]:
    """Load and normalize questions from a JSONL file."""

    questions = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            item = json.loads(line)

            try:
                questions.append(
                    normalize_question(item, line_number)
                )
            except ValueError as error:
                print(f"Skipping question: {error}")

    return questions


def select_sample(
    questions: list[dict],
    sample_size: int = 100,
    seed: int = 42,
) -> list[dict]:
    """Select a reproducible random sample."""

    if sample_size > len(questions):
        raise ValueError(
            f"Requested {sample_size} questions, "
            f"but only {len(questions)} are available."
        )

    rng = random.Random(seed)
    return rng.sample(questions, sample_size)
