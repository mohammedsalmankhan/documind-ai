import hashlib
import json
import math
import statistics

from collections import Counter
from pathlib import Path


DATASET_PATH = Path(
    "evaluation/datasets/ground_truth.json"
)

DENSE_REPORT = Path(
    "evaluation/reports/generation_full_evaluation.json"
)

HYBRID_REPORT = Path(
    "evaluation/reports/hybrid_generation_v2/orion_evaluation.json"
)

OUTPUT_PATH = Path(
    "evaluation/reports/architecture_comparison.json"
)


def load_json(path: Path) -> dict:

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def percentile(values: list[float], q: float) -> float:

    if not values:
        raise ValueError("Empty latency dataset.")

    if not 0 <= q <= 100:
        raise ValueError("Invalid percentile.")

    ordered = sorted(values)

    position = (len(ordered) - 1) * q / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (
            ordered[upper] - ordered[lower]
        )
    )


def select_results(
    report: dict,
    question_ids: list[str],
) -> list[dict]:

    indexed = {}

    for result in report["results"]:

        question_id = result["question_id"]

        if question_id in indexed:
            raise ValueError(
                f"Duplicate result: {question_id}"
            )

        indexed[question_id] = result

    missing = set(question_ids) - set(indexed)

    if missing:
        raise ValueError(
            f"Missing questions: {sorted(missing)}"
        )

    selected = [
        indexed[question_id]
        for question_id in question_ids
    ]

    for result in selected:

        if result["status"] == "execution_error":
            raise ValueError(
                "Incomplete benchmark result."
            )

        latency = result["latency_seconds"]

        if not math.isfinite(latency) or latency < 0:
            raise ValueError("Invalid latency.")

    return selected


def calculate_metrics(results: list[dict]) -> dict:

    if not results:
        raise ValueError("No evaluation results.")

    answerable = [
        result for result in results
        if result["answerable"]
    ]

    unsupported = [
        result for result in results
        if not result["answerable"]
    ]

    latencies = [
        result["latency_seconds"]
        for result in results
    ]

    def rate(items, key):

        if not items:
            return None

        return sum(
            item[key] is True
            for item in items
        ) / len(items)

    def mean_latency(items):

        if not items:
            return None

        return statistics.mean(
            item["latency_seconds"]
            for item in items
        )

    return {
        "total_questions": len(results),
        "answerable_questions": len(answerable),
        "unsupported_questions": len(unsupported),

        "answer_match_rate": rate(
            answerable, "answer_match"
        ),

        "citation_hit_rate": rate(
            answerable, "citation_hit"
        ),

        "supported_answer_pass_rate": rate(
            answerable, "passed"
        ),

        "abstention_accuracy": rate(
            unsupported, "abstained"
        ),

        "overall_pass_rate": rate(
            results, "passed"
        ),

        "mean_latency_seconds": statistics.mean(
            latencies
        ),

        "median_latency_seconds": statistics.median(
            latencies
        ),

        "p95_latency_seconds": percentile(
            latencies, 95
        ),

        "min_latency_seconds": min(latencies),

        "max_latency_seconds": max(latencies),

        "answerable_mean_latency_seconds": (
            mean_latency(answerable)
        ),

        "unsupported_mean_latency_seconds": (
            mean_latency(unsupported)
        ),

        "status_distribution": dict(
            Counter(
                result["status"]
                for result in results
            )
        ),
    }


def percentage_change(
    baseline: float,
    current: float,
) -> float | None:

    if baseline == 0:
        return None

    return (
        (current - baseline) / baseline
    ) * 100


def compare_architectures() -> dict:

    dataset = load_json(DATASET_PATH)

    dense_report = load_json(DENSE_REPORT)
    hybrid_report = load_json(HYBRID_REPORT)

    questions = [
        item for item in dataset["questions"]
        if item["document"] == "orion"
    ]

    question_ids = [
        item["id"] for item in questions
    ]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate dataset IDs.")

    dataset_hash = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    for report in (dense_report, hybrid_report):

        summary = report["summary"]

        if summary["dataset"] != dataset["dataset_name"]:
            raise ValueError("Dataset name mismatch.")

        if summary["dataset_version"] != dataset["version"]:
            raise ValueError("Dataset version mismatch.")

    configuration = hybrid_report["configuration"]

    if configuration["dataset_sha256"] != dataset_hash:
        raise ValueError("Dataset fingerprint mismatch.")

    if configuration["document_scope"] != "orion_only":
        raise ValueError("Unexpected document scope.")

    dense_results = select_results(
        dense_report, question_ids
    )

    hybrid_results = select_results(
        hybrid_report, question_ids
    )

    paired_results = []

    for question, dense, hybrid in zip(
        questions,
        dense_results,
        hybrid_results,
    ):

        expected_document = dataset["documents"][
            question["document"]
        ]["filename"]

        for result in (dense, hybrid):

            if result["question"] != question["question"]:
                raise ValueError("Question text mismatch.")

            if result["document"] != expected_document:
                raise ValueError("Document mismatch.")

            if result["answerable"] != question["answerable"]:
                raise ValueError("Answerability mismatch.")

            if result["expected_answer"] != question["expected_answer"]:
                raise ValueError("Expected answer mismatch.")

        dense_latency = dense["latency_seconds"]
        hybrid_latency = hybrid["latency_seconds"]

        paired_results.append({
            "question_id": question["id"],
            "answerable": question["answerable"],
            "dense_status": dense["status"],
            "hybrid_status": hybrid["status"],
            "dense_passed": dense["passed"],
            "hybrid_passed": hybrid["passed"],
            "dense_latency_seconds": dense_latency,
            "hybrid_latency_seconds": hybrid_latency,
            "latency_difference_seconds": (
                hybrid_latency - dense_latency
            ),
        })

    dense_metrics = calculate_metrics(dense_results)
    hybrid_metrics = calculate_metrics(hybrid_results)

    latency_keys = [
        "mean_latency_seconds",
        "median_latency_seconds",
        "p95_latency_seconds",
        "min_latency_seconds",
        "max_latency_seconds",
        "answerable_mean_latency_seconds",
        "unsupported_mean_latency_seconds",
    ]

    changes = {
        key: percentage_change(
            dense_metrics[key],
            hybrid_metrics[key],
        )
        for key in latency_keys
        if dense_metrics[key] is not None
        and hybrid_metrics[key] is not None
    }

    def error_count(report):

        return sum(
            error.get("question_id") in question_ids
            for error in report.get(
                "execution_errors", []
            )
        )

    return {
        "comparison_version": "1.0.0",

        "dataset": dataset["dataset_name"],

        "dataset_version": dataset["version"],

        "dataset_sha256": dataset_hash,

        "document_scope": "orion_only",

        "compared_questions": len(question_ids),

        "question_ids": question_ids,

        "dense_v1": {
            "top_k": dense_report["summary"]["top_k"],
            "min_score": dense_report["summary"]["min_score"],
            "metrics": dense_metrics,
            "recorded_execution_errors": error_count(
                dense_report
            ),
        },

        "hybrid_v2": {
            "configuration": configuration,
            "metrics": hybrid_metrics,
            "recorded_execution_errors": error_count(
                hybrid_report
            ),
        },

        "latency_percentage_changes": changes,

        "paired_latency_summary": {
            "hybrid_faster": sum(
                item["latency_difference_seconds"] < 0
                for item in paired_results
            ),
            "dense_faster": sum(
                item["latency_difference_seconds"] > 0
                for item in paired_results
            ),
            "equal_latency": sum(
                item["latency_difference_seconds"] == 0
                for item in paired_results
            ),
        },

        "limitations": [
            "Small synthetic document with two chunks.",
            "Different retrieval configurations.",
            "Separate LLM execution sessions.",
            "Latency includes provider variability.",
            "Automated answer matching is not factual verification.",
            "Citation hits do not establish factual entailment.",
            "Dense report has no dataset fingerprint.",
            "Smoke results reused in hybrid benchmark.",
            "Execution error history may not capture every API attempt.",
            "No repeated trials or statistical significance testing.",
        ],

        "paired_results": paired_results,
    }


def save_report(report: dict) -> None:

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    temporary_path.replace(OUTPUT_PATH)


def main():

    report = compare_architectures()

    save_report(report)

    dense = report["dense_v1"]["metrics"]
    hybrid = report["hybrid_v2"]["metrics"]

    print("\nARCHITECTURE COMPARISON")
    print("=" * 78)

    print(
        "Matched questions:",
        report["compared_questions"],
    )

    print(
        f"\n{'Metric':<38}"
        f"{'Dense V1':>18}"
        f"{'Hybrid V2':>18}"
    )

    print("-" * 78)

    for key in dense:

        if isinstance(dense[key], dict):
            continue

        if dense[key] is None or hybrid[key] is None:
            continue

        print(
            f"{key:<38}"
            f"{dense[key]:>18.4f}"
            f"{hybrid[key]:>18.4f}"
        )

    print("\nLATENCY PERCENTAGE CHANGES")
    print(json.dumps(
        report["latency_percentage_changes"],
        indent=2,
    ))

    print("\nPAIRED LATENCY SUMMARY")
    print(json.dumps(
        report["paired_latency_summary"],
        indent=2,
    ))

    print("\nSTATUS DISTRIBUTIONS")

    print("Dense V1:", dense["status_distribution"])
    print("Hybrid V2:", hybrid["status_distribution"])

    print("\nReport saved:", OUTPUT_PATH)

    print("API requests made: 0")


if __name__ == "__main__":
    main()
