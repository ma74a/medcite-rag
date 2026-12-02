
import json
from pathlib import Path

from rich.console import Console
from rich.progress import track
from rich.table import Table

from src.config import config
from src.rag_pipeline import RAGPipeline

from evaluation.dataset import load_questions, select_sample
from evaluation.metrics import calculate_metrics, compare_metrics
from evaluation.runner import MCQEvaluator


console = Console()

EVALUATION_DIR = Path(__file__).parent
RESULTS_DIR = EVALUATION_DIR / "results"

TEST_DATA_PATH = config.EVALUATION_DATA_DIR / "test.jsonl"

SAMPLE_SIZE = 2
RANDOM_SEED = 42


def save_jsonl(path: Path, records: list[dict]) -> None:
    """Save records as JSON Lines."""

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def save_json(path: Path, data: dict) -> None:
    """Save a JSON object."""

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    console.print("\n[bold cyan]MedCite RAG Evaluation[/bold cyan]\n")

    # 1. Load questions
    console.print("[cyan]Loading test questions...[/cyan]")

    questions = load_questions(TEST_DATA_PATH)

    console.print(f"Loaded questions: {len(questions)}")

    # 2. Select reproducible sample
    sample = select_sample(
        questions,
        sample_size=SAMPLE_SIZE,
        seed=RANDOM_SEED,
    )

    console.print(
        f"Selected {len(sample)} questions "
        f"(seed={RANDOM_SEED})\n"
    )

    # Save the exact sample for reproducibility.
    save_jsonl(
        RESULTS_DIR / "evaluation_sample.jsonl",
        sample,
    )

    # 3. Initialize RAG components
    pipeline = RAGPipeline()

    try:
        evaluator = MCQEvaluator(pipeline)

        results = []

        # 4. Evaluate questions
        for question in track(
            sample,
            description="Evaluating questions...",
        ):
            result = evaluator.evaluate_question(question)
            results.append(result)

        # 5. Save detailed results
        save_jsonl(
            RESULTS_DIR / "detailed_results.jsonl",
            results,
        )

        # 6. Calculate metrics
        baseline_results = [
            {
                "predicted_option": item["baseline"]["predicted_option"],
                "correct_option": item["correct_option"],
                "refused": item["baseline"]["refused"],
            }
            for item in results
        ]

        rag_results = [
            {
                "predicted_option": item["rag"]["predicted_option"],
                "correct_option": item["correct_option"],
                "refused": item["rag"]["refused"],
            }
            for item in results
        ]

        baseline_metrics = calculate_metrics(
            baseline_results,
            "Closed-book",
        )

        rag_metrics = calculate_metrics(
            rag_results,
            "RAG",
        )

        comparison = compare_metrics(
            baseline_metrics,
            rag_metrics,
        )

        summary = {
            "sample_size": len(sample),
            "random_seed": RANDOM_SEED,
            "baseline": baseline_metrics,
            "rag": rag_metrics,
            "comparison": comparison,
        }

        save_json(
            RESULTS_DIR / "summary.json",
            summary,
        )

        # 7. Display summary
        table = Table(title="Evaluation Results")

        table.add_column("Metric")
        table.add_column("Closed-book", justify="center")
        table.add_column("RAG", justify="center")

        table.add_row(
            "Accuracy",
            f'{baseline_metrics["accuracy"]:.2%}',
            f'{rag_metrics["accuracy"]:.2%}',
        )

        table.add_row(
            "Refusal rate",
            f'{baseline_metrics["refusal_rate"]:.2%}',
            f'{rag_metrics["refusal_rate"]:.2%}',
        )

        table.add_row(
            "Correct answers",
            str(baseline_metrics["correct"]),
            str(rag_metrics["correct"]),
        )

        console.print()
        console.print(table)

        improvement = comparison["accuracy_improvement"]

        console.print(
            f"\nAccuracy improvement: [bold]{improvement:+.2%}[/bold]"
        )

        console.print("\n[green]Evaluation completed.[/green]")
        console.print(f"Results saved in: {RESULTS_DIR}")

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
