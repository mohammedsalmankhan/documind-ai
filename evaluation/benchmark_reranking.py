import json
from pathlib import Path

from app.retrieval.weighted_hybrid_retriever import (
    WeightedHybridRetriever,
)

from app.retrieval.reranked_retriever import (
    RerankedHybridRetriever,
)

from app.retrieval.reranker import (
    MODEL_NAME,
    get_reranking_model,
)

from app.services.embeddings import embed_text

from evaluation.retrieval_evaluator import (
    RetrievalEvaluator,
)


DATASETS = {
    "development": Path(
        "evaluation/datasets/lstm_ground_truth.json"
    ),
    "validation": Path(
        "evaluation/datasets/lstm_validation.json"
    ),
}

REPORT_DIR = Path(
    "evaluation/reports/research/reranking"
)

TOP_K = 10
CANDIDATE_K = 20


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if MODEL_NAME != "cross-encoder/ms-marco-MiniLM-L12-v2":
        raise RuntimeError("Unexpected reranking model.")

    print("Reranking model:", MODEL_NAME)

    print("\nWarming up embedding model...")

    embed_text("Retrieval benchmark warm-up")

    print("Warming up cross-encoder...")

    get_reranking_model().predict(
        [("Python", "Python programming language")],
        show_progress_bar=False,
    )

    methods = {
        "equal_hybrid": WeightedHybridRetriever(
            candidate_k=CANDIDATE_K,
            rrf_constant=60,
            dense_weight=0.5,
            sparse_weight=0.5,
        ),

        "reranked_hybrid": RerankedHybridRetriever(
            candidate_k=CANDIDATE_K,
        ),
    }

    summaries = []

    for dataset_name, dataset_path in DATASETS.items():

        evaluator = RetrievalEvaluator(
            dataset_path=dataset_path
        )

        for method_name, retriever in methods.items():

            print("\n" + "=" * 70)
            print("DATASET:", dataset_name)
            print("METHOD:", method_name)
            print("=" * 70)

            evaluator.retriever = retriever

            report = evaluator.evaluate(
                top_k=TOP_K,
                min_score=None,
            )

            report["configuration"] = {
                "candidate_k": CANDIDATE_K,
                "top_k": TOP_K,
                "dense_weight": 0.5,
                "sparse_weight": 0.5,
                "rrf_constant": 60,
                "reranking_model": (
                    MODEL_NAME
                    if method_name == "reranked_hybrid"
                    else None
                ),
                "score_type": (
                    "cross_encoder"
                    if method_name == "reranked_hybrid"
                    else "weighted_rrf"
                ),
            }

            evaluator.save_report(
                report,
                REPORT_DIR / (
                    f"{dataset_name}_{method_name}.json"
                ),
            )

            summaries.append({
                "split": dataset_name,
                "method": method_name,
                **report["summary"],
            })

    summary_path = (
        REPORT_DIR / "reranking_summary.json"
    )

    summary_path.write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 105)
    print("FULL RERANKING BENCHMARK")
    print("=" * 105)

    print(
        f"{'Dataset':<14}"
        f"{'Method':<20}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'MRR':<10}"
        f"{'Hit Rate':<12}"
        f"{'Latency(ms)':<15}"
    )

    for s in summaries:

        print(
            f'{s["split"]:<14}'
            f'{s["method"]:<20}'
            f'{s["mean_precision_at_k"]:<12.4f}'
            f'{s["mean_recall_at_k"]:<12.4f}'
            f'{s["mean_reciprocal_rank"]:<10.4f}'
            f'{s["hit_rate"]:<12.4f}'
            f'{s["mean_retrieval_latency_seconds"] * 1000:<15.2f}'
        )

    print("\nReports saved to:", REPORT_DIR)
    print("Full reranking benchmark completed!")


if __name__ == "__main__":
    main()
