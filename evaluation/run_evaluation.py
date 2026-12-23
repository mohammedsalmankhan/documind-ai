import argparse
import hashlib
import json
import os

from pathlib import Path

from evaluation.generation_evaluator import (
    GenerationEvaluator,
)


DATASET_PATH = Path(
    "evaluation/datasets/ground_truth.json"
)

REPORT_DIR = Path(
    "evaluation/reports/hybrid_generation_v2"
)

TOP_K = 10
BATCH_SIZE = 5
DELAY_SECONDS = 10.0


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def build_configuration(dataset, include_research):

    return {
        "pipeline_version": "hybrid_generation_v2",
        "dataset": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "dataset_sha256": hashlib.sha256(
            DATASET_PATH.read_bytes()
        ).hexdigest(),
        "document_scope": (
            "all_dataset_documents"
            if include_research
            else "orion_only"
        ),
        "retrieval_method": "weighted_hybrid_rrf",
        "score_type": "weighted_rrf",
        "top_k": TOP_K,
        "candidate_k": 20,
        "dense_weight": 0.5,
        "sparse_weight": 0.5,
        "rrf_constant": 60,
        "answerability_method": "structured_evidence",
        "llm_model": os.getenv("GEMINI_MODEL"),
    }


def run_evaluation(
    include_research=False,
    dry_run=False,
):

    dataset = load_json(DATASET_PATH)

    configuration = build_configuration(
        dataset,
        include_research,
    )

    if include_research:

        questions = dataset["questions"]

        report_path = (
            REPORT_DIR / "full_evaluation.json"
        )

    else:

        questions = [
            item for item in dataset["questions"]
            if item["document"] == "orion"
        ]

        report_path = (
            REPORT_DIR / "orion_evaluation.json"
        )

    if not questions:
        raise ValueError("No evaluation questions found.")

    valid_ids = {
        item["id"] for item in questions
    }

    if len(valid_ids) != len(questions):
        raise ValueError("Duplicate question IDs.")

    completed = {}
    execution_errors = []

    if report_path.exists():

        report = load_json(report_path)

        if report["configuration"] != configuration:

            raise ValueError(
                f"Incompatible report: {report_path}"
            )

        execution_errors.extend(
            report.get("execution_errors", [])
        )

        for result in report["results"]:

            if (
                result["question_id"] in valid_ids
                and result["status"] != "execution_error"
            ):

                completed[result["question_id"]] = result

    pending_ids = [
        item["id"] for item in questions
        if item["id"] not in completed
    ]

    print("\nEVALUATION CONFIGURATION")
    print("=" * 60)

    print(
        json.dumps(configuration, indent=2)
    )

    print("\nTotal questions:", len(questions))
    print("Completed:", len(completed))
    print("Remaining:", len(pending_ids))
    print("Report:", report_path)

    if dry_run:

        print("\nDRY RUN COMPLETE")
        print("No LLM requests made.")
        print("No reports modified.")

        return

    if pending_ids:

        batch_ids = pending_ids[:BATCH_SIZE]

        print("\nCurrent batch:", batch_ids)

        evaluator = GenerationEvaluator(
            dataset_path=DATASET_PATH,
        )

        batch_report = evaluator.evaluate(
            top_k=TOP_K,
            question_ids=batch_ids,
            delay_seconds=DELAY_SECONDS,
        )

        for result in batch_report["results"]:

            if result["status"] == "execution_error":

                execution_errors.append({
                    "question_id": result["question_id"],
                    "error_type": result["error_type"],
                })

                continue

            completed[result["question_id"]] = result

    results = [
        completed[item["id"]]
        for item in questions
        if item["id"] in completed
    ]

    summary = GenerationEvaluator.calculate_metrics(
        results
    )

    summary.update({
        "dataset": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "pipeline_version": "hybrid_generation_v2",
        "top_k": TOP_K,
        "total_questions": len(questions),
        "remaining_questions": (
            len(questions) - len(results)
        ),
        "recorded_execution_errors": len(
            execution_errors
        ),
    })

    final_report = {
        "configuration": configuration,
        "summary": summary,
        "results": results,
        "execution_errors": execution_errors,
    }

    GenerationEvaluator.save_report(
        final_report,
        report_path,
    )

    print("\nGENERATION EVALUATION SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=2))

    if summary["remaining_questions"]:

        print(
            "\nEvaluation partially complete."
        )

        print(
            "Run the same command again "
            "when API quota permits."
        )

    else:

        print(
            "\nFull selected dataset evaluation completed!"
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify configuration without API requests.",
    )

    parser.add_argument(
        "--include-research",
        action="store_true",
        help="Include research-document questions.",
    )

    args = parser.parse_args()

    run_evaluation(
        include_research=args.include_research,
        dry_run=args.dry_run,
    )
