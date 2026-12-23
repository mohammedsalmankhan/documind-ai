
import json

from pathlib import Path

from app.services.embeddings import embed_text

from evaluation.retrieval_evaluator import (
    RetrievalEvaluator,
)


DATASET_PATH = Path(
    "evaluation/datasets/ground_truth.json"
)

REPORT_DIR = Path(
    "evaluation/reports"
)

TOP_K_VALUES = [1, 2, 3, 4, 5, 10]


def run_top_k_benchmark():

    evaluator = RetrievalEvaluator(
        DATASET_PATH
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Initialise the embedding model before timing
    print("Warming up embedding model...")

    embed_text("Embedding model warm-up")

    print("Warm-up complete.")

    summaries = []

    for top_k in TOP_K_VALUES:

        print("\n" + "=" * 60)
        print(f"BENCHMARK: TOP K = {top_k}")
        print("=" * 60)

        report = evaluator.evaluate(
            top_k=top_k,
            min_score=None,
        )

        summaries.append(
            report["summary"]
        )

        evaluator.save_report(
            report,
            REPORT_DIR /
            f"retrieval_top_k_{top_k}.json",
        )

    output_path = (
        REPORT_DIR /
        "top_k_benchmark_summary.json"
    )

    output_path.write_text(
        json.dumps(
            summaries,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print("TOP K BENCHMARK RESULTS")
    print("=" * 90)

    print(
        f'{"K":<5}'
        f'{"Precision":<14}'
        f'{"Recall":<14}'
        f'{"MRR":<12}'
        f'{"Hit Rate":<14}'
        f'{"Latency(ms)":<14}'
    )

    print("-" * 90)

    for summary in summaries:

        print(
            f'{summary["top_k"]:<5}'
            f'{summary["mean_precision_at_k"]:<14.4f}'
            f'{summary["mean_recall_at_k"]:<14.4f}'
            f'{summary["mean_reciprocal_rank"]:<12.4f}'
            f'{summary["hit_rate"]:<14.4f}'
            f'{summary["mean_retrieval_latency_seconds"] * 1000:<14.2f}'
        )

    print("\nSummary saved to:", output_path)


if __name__ == "__main__":

    run_top_k_benchmark()
