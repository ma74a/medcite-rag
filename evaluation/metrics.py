
def calculate_metrics(results: list[dict], experiment: str) -> dict:
    """Calculate MCQ accuracy and refusal statistics."""

    total = len(results)

    if total == 0:
        return {
            "experiment": experiment,
            "total_questions": 0,
            "accuracy": 0.0,
            "correct": 0,
            "refusals": 0,
            "refusal_rate": 0.0,
        }

    correct = sum(
        result["predicted_option"] == result["correct_option"]
        for result in results
    )

    refusals = sum(
        result["refused"] for result in results
    )

    answered = total - refusals

    answered_correct = sum(
        result["predicted_option"] == result["correct_option"]
        for result in results
        if not result["refused"]
    )

    return {
        "experiment": experiment,
        "total_questions": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "refusals": refusals,
        "refusal_rate": round(refusals / total, 4),
        "accuracy_on_answered": (
            round(answered_correct / answered, 4)
            if answered else 0.0
        ),
    }


def compare_metrics(
    baseline: dict,
    rag: dict,
) -> dict:
    """Compare RAG accuracy against the closed-book baseline."""

    return {
        "baseline_accuracy": baseline["accuracy"],
        "rag_accuracy": rag["accuracy"],
        "accuracy_improvement": round(
            rag["accuracy"] - baseline["accuracy"], 4
        ),
        "baseline_refusal_rate": baseline["refusal_rate"],
        "rag_refusal_rate": rag["refusal_rate"],
    }
