
import json
import time

from pathlib import Path

from app.retrieval.postgres_retriever import (
    PostgresRetriever,
)

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    hit_at_k,
    mean,
)


class RetrievalEvaluator:

    def __init__(
        self,
        dataset_path: str | Path,
    ):

        self.dataset_path = Path(dataset_path)

        self.dataset = json.loads(
            self.dataset_path.read_text(
                encoding="utf-8"
            )
        )

        self.retriever = PostgresRetriever()

    # ==========================================
    # EVALUATE INDIVIDUAL QUESTION
    # ==========================================

    def evaluate_question(
        self,
        item: dict,
        top_k: int = 4,
        min_score: float | None = None,
    ) -> dict:

        document = self.dataset["documents"][
            item["document"]
        ]

        document_id = document["document_id"]

        relevant_chunks = {
            str(chunk_id)
            for chunk_id in item["relevant_chunks"]
        }

        # Measure retrieval latency
        start_time = time.perf_counter()

        results = self.retriever.search(
            query=item["question"],
            top_k=top_k,
            document_id=document_id,
        )

        latency = (
            time.perf_counter() - start_time
        )

        # Optional relevance filtering
        if min_score is not None:

            results = [
                result
                for result in results
                if result.score >= min_score
            ]

        # Verify document-specific retrieval
        scope_valid = all(
            result.document.metadata.get(
                "document_id"
            ) == document_id
            for result in results
        )

        retrieved_chunks = [
            str(
                result.document.metadata["chunk_id"]
            )
            for result in results
            if result.document.metadata.get(
                "document_id"
            ) == document_id
        ]

        scores = [
            round(result.score, 6)
            for result in results
        ]

        # Calculate metrics only for answerable questions
        if item["answerable"]:

            precision = precision_at_k(
                retrieved_chunks,
                relevant_chunks,
                top_k,
            )

            recall = recall_at_k(
                retrieved_chunks,
                relevant_chunks,
                top_k,
            )

            rr = reciprocal_rank(
                retrieved_chunks,
                relevant_chunks,
            )

            hit = hit_at_k(
                retrieved_chunks,
                relevant_chunks,
                top_k,
            )

        else:

            precision = None
            recall = None
            rr = None
            hit = None

        return {
            "question_id": item["id"],
            "question": item["question"],
            "document": document["filename"],
            "answerable": item["answerable"],
            "category": item.get(
                "category",
                "answerable",
            ),
            "top_k": top_k,
            "min_score": min_score,
            "relevant_chunks": item["relevant_chunks"],
            "retrieved_chunks": retrieved_chunks,
            "retrieved_count": len(results),
            "similarity_scores": scores,
            "max_similarity": max(
                scores,
                default=None,
            ),
            "precision_at_k": precision,
            "recall_at_k": recall,
            "reciprocal_rank": rr,
            "hit_at_k": hit,
            "scope_valid": scope_valid,
            "retrieval_latency_seconds": round(
                latency,
                6,
            ),
        }

    # ==========================================
    # EVALUATE COMPLETE DATASET
    # ==========================================

    def evaluate(
        self,
        top_k: int = 4,
        min_score: float | None = None,
    ) -> dict:

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive."
            )

        if min_score is not None:

            if not 0 <= min_score <= 1:

                raise ValueError(
                    "min_score must be between 0 and 1."
                )

        results = []

        for item in self.dataset["questions"]:

            result = self.evaluate_question(
                item=item,
                top_k=top_k,
                min_score=min_score,
            )

            results.append(result)

            print(
                f'{item["id"]} | '
                f'Retrieved: {result["retrieved_count"]} | '
                f'Latency: '
                f'{result["retrieval_latency_seconds"]:.3f}s'
            )

        answerable = [
            result
            for result in results
            if result["answerable"]
        ]

        unanswerable = [
            result
            for result in results
            if not result["answerable"]
        ]

        # Answerable question metrics
        summary = {
            "dataset": self.dataset["dataset_name"],
            "dataset_version": self.dataset["version"],
            "top_k": top_k,
            "min_score": min_score,
            "total_questions": len(results),
            "answerable_questions": len(answerable),
            "unanswerable_questions": len(unanswerable),

            "mean_precision_at_k": mean([
                result["precision_at_k"]
                for result in answerable
            ]),

            "mean_recall_at_k": mean([
                result["recall_at_k"]
                for result in answerable
            ]),

            "mean_reciprocal_rank": mean([
                result["reciprocal_rank"]
                for result in answerable
            ]),

            "hit_rate": mean([
                result["hit_at_k"]
                for result in answerable
            ]),

            "mean_retrieved_count": mean([
                result["retrieved_count"]
                for result in results
            ]),

            "mean_retrieval_latency_seconds": mean([
                result["retrieval_latency_seconds"]
                for result in results
            ]),

            "document_scope_pass_rate": mean([
                float(result["scope_valid"])
                for result in results
            ]),

            "unsupported_query_rejection_rate": mean([
                float(result["retrieved_count"] == 0)
                for result in unanswerable
            ]),
        }

        return {
            "summary": summary,
            "results": results,
        }

    # ==========================================
    # SAVE EVALUATION REPORT
    # ==========================================

    @staticmethod
    def save_report(
        report: dict,
        output_path: str | Path,
    ):

        path = Path(output_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print(f"\nReport saved to: {path}")
