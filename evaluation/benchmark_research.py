
import json
from pathlib import Path

from evaluation.retrieval_evaluator import (
    RetrievalEvaluator,
)


DATASET_PATH = Path(
    "evaluation/datasets/lstm_ground_truth.json"
)

REPORT_DIR = Path(
    "evaluation/reports/research"
)

TOP_K_VALUES = [1, 2, 3, 4, 5, 10]


def run_benchmark():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    evaluator = RetrievalEvaluator(
        dataset_path=DATASET_PATH,
    )

    summaries = []

    for top_k in TOP_K_VALUES:

        print("\n" + "=" * 65)
        print(f"RESEARCH BENCHMARK: TOP K = {top_k}")
        print("=" * 65)

        report = evaluator.evaluate(
            top_k=top_k,
        )

        summary = report["summary"]

        summaries.append(summary)

        evaluator.save_report(
            report,
            REPORT_DIR / f"retrieval_k{top_k}.json",
        )

    output = {
        "benchmark": "LSTM Research Paper Retrieval",
        "dataset": str(DATASET_PATH),
        "top_k_values": TOP_K_VALUES,
        "results": summaries,
    }

    summary_path = (
        REPORT_DIR / "top_k_benchmark_summary.json"
    )

    summary_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\nRESEARCH RETRIEVAL BENCHMARK RESULTS")
    print("=" * 85)

    print(
        f"{'K':<5}"
        f"{'Precision':<13}"
        f"{'Recall':<13}"
        f"{'MRR':<13}"
        f"{'Hit Rate':<13}"
        f"{'Latency(ms)':<15}"
    )

    for s in summaries:

        print(
            f"{s['top_k']:<5}"
            f"{s['mean_precision_at_k']:<13.4f}"
            f"{s['mean_recall_at_k']:<13.4f}"
            f"{s['mean_reciprocal_rank']:<13.4f}"
            f"{s['hit_rate']:<13.4f}"
            f"{s['mean_retrieval_latency_seconds'] * 1000:<15.2f}"
        )

    print("\nBenchmark completed!")
    print("Summary saved to:", summary_path)


if __name__ == "__main__":

    run_benchmark()
