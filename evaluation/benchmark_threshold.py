
import json
from pathlib import Path

from app.services.embeddings import embed_text
from evaluation.retrieval_evaluator import RetrievalEvaluator


DATASET_PATH = Path(
    "evaluation/datasets/ground_truth.json"
)

REPORT_DIR = Path("evaluation/reports")

TOP_K = 2

THRESHOLDS = [
    0.00,
    0.10,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.60,
    0.65,
    0.70,
]


def run_threshold_benchmark():

    evaluator = RetrievalEvaluator(DATASET_PATH)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Warming up embedding model...")

    embed_text("Embedding model warm-up")

    summaries = []

    for threshold in THRESHOLDS:

        print("\n" + "=" * 60)
        print(f"THRESHOLD: {threshold:.2f}")
        print("=" * 60)

        report = evaluator.evaluate(
            top_k=TOP_K,
            min_score=threshold,
        )

        summary = report["summary"]

        answerable = [
            result
            for result in report["results"]
            if result["answerable"]
        ]

        # Answerable questions losing all context
        false_rejections = sum(
            result["retrieved_count"] == 0
            for result in answerable
        )

        false_rejection_rate = (
            false_rejections / len(answerable)
            if answerable
            else 0.0
        )

        summary["false_rejection_rate"] = (
            false_rejection_rate
        )

        summary["false_rejection_count"] = (
            false_rejections
        )

        # Balance evidence retrieval and
        # unsupported-query rejection
        summary["balanced_retrieval_score"] = (
            summary["hit_rate"]
            + summary["unsupported_query_rejection_rate"]
        ) / 2

        summaries.append(summary)

        evaluator.save_report(
            report,
            REPORT_DIR /
            f"retrieval_threshold_{threshold:.2f}.json",
        )

    output_path = (
        REPORT_DIR /
        "threshold_benchmark_summary.json"
    )

    output_path.write_text(
        json.dumps(
            summaries,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 110)
    print("SIMILARITY THRESHOLD BENCHMARK RESULTS")
    print("=" * 110)

    print(
        f'{"Threshold":<12}'
        f'{"Precision":<12}'
        f'{"Recall":<12}'
        f'{"Hit Rate":<12}'
        f'{"Rejection":<12}'
        f'{"False Reject":<15}'
        f'{"Balanced":<12}'
    )

    print("-" * 110)

    for s in summaries:

        print(
            f'{s["min_score"]:<12.2f}'
            f'{s["mean_precision_at_k"]:<12.4f}'
            f'{s["mean_recall_at_k"]:<12.4f}'
            f'{s["hit_rate"]:<12.4f}'
            f'{s["unsupported_query_rejection_rate"]:<12.4f}'
            f'{s["false_rejection_rate"]:<15.4f}'
            f'{s["balanced_retrieval_score"]:<12.4f}'
        )

    best = max(
        summaries,
        key=lambda s: (
            s["balanced_retrieval_score"],
            s["hit_rate"],
            s["mean_recall_at_k"],
        ),
    )

    print("\nBEST EXPERIMENTAL CONFIGURATION")
    print("=" * 60)

    print(
        json.dumps(
            best,
            indent=2,
        )
    )

    print("\nSummary saved to:", output_path)


if __name__ == "__main__":

    run_threshold_benchmark()
