import inspect
import json
from pathlib import Path

from app.retrieval.postgres_retriever import PostgresRetriever
from app.retrieval.sparse_retriever import SparseRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.services.embeddings import embed_text

from evaluation.retrieval_evaluator import RetrievalEvaluator


DATASET_PATH = Path(
    "evaluation/datasets/lstm_ground_truth.json"
)

REPORT_DIR = Path(
    "evaluation/reports/research/hybrid"
)

TOP_K_VALUES = [1, 3, 5, 10]


def main():

    source = inspect.getsource(SparseRetriever)

    if "string_agg" not in source:
        raise RuntimeError("Flexible sparse retrieval is required.")
    if "plainto_tsquery" in source:
        raise RuntimeError("Unexpected strict sparse retrieval.")

    print("Flexible sparse retrieval verified.")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configurations = {
        "dense": PostgresRetriever(),
        "sparse": SparseRetriever(),
        "hybrid_c10": HybridRetriever(
            candidate_k=10,
            rrf_constant=60,
        ),
        "hybrid_c20": HybridRetriever(
            candidate_k=20,
            rrf_constant=60,
        ),
    }

    print("Warming up embedding model...")

    embed_text("Retrieval benchmark warm-up")

    evaluator = RetrievalEvaluator(
        dataset_path=DATASET_PATH
    )

    summaries = []

    for name, retriever in configurations.items():

        evaluator.retriever = retriever

        for top_k in TOP_K_VALUES:

            print("\n" + "=" * 60)
            print("METHOD:", name)
            print("TOP K:", top_k)
            print("=" * 60)

            report = evaluator.evaluate(
                top_k=top_k,
                min_score=None,
            )

            report["retrieval_method"] = name

            report_path = (
                REPORT_DIR /
                f"{name}_k{top_k}.json"
            )

            evaluator.save_report(
                report,
                report_path,
            )

            summary = {
                "method": name,
                **report["summary"],
            }

            summaries.append(summary)

    output = {
        "benchmark": "Retrieval Architecture Comparison",
        "dataset": str(DATASET_PATH),
        "top_k_values": TOP_K_VALUES,
        "threshold_applied": False,
        "results": summaries,
    }

    summary_path = (
        REPORT_DIR /
        "architecture_benchmark_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print("RETRIEVAL ARCHITECTURE BENCHMARK")
    print("=" * 90)

    print(
        f"{'Method':<15}"
        f"{'K':<5}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'MRR':<12}"
        f"{'Hit Rate':<12}"
        f"{'Latency(ms)':<15}"
    )

    for s in summaries:

        latency_ms = (
            s["mean_retrieval_latency_seconds"]
            * 1000
        )

        print(
            f'{s["method"]:<15}'
            f'{s["top_k"]:<5}'
            f'{s["mean_precision_at_k"]:<12.4f}'
            f'{s["mean_recall_at_k"]:<12.4f}'
            f'{s["mean_reciprocal_rank"]:<12.4f}'
            f'{s["hit_rate"]:<12.4f}'
            f'{latency_ms:<15.2f}'
        )

    print("\nReports saved to:", REPORT_DIR)
    print("Architecture benchmark completed!")


if __name__ == "__main__":
    main()
