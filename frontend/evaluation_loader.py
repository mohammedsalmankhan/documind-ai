import json
import math

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "evaluation" / "reports"


class EvaluationLoadError(Exception):
    """Raised when an evaluation report cannot be loaded."""


REPORT_PATHS = {
    "generation": (
        "hybrid_generation_v2/orion_evaluation.json"
    ),
    "comparison": (
        "architecture_comparison.json"
    ),
    "validation": (
        "research/validation/validation_summary.json"
    ),
    "reranking": (
        "research/reranking/reranking_summary.json"
    ),
    "weighted": (
        "research/weighted/weighted_summary.json"
    ),
    "architecture": (
        "research/hybrid/architecture_benchmark_summary.json"
    ),
}


GENERATION_RATE_FIELDS = (
    "answer_match_rate",
    "citation_hit_rate",
    "supported_answer_pass_rate",
    "abstention_accuracy",
    "overall_pass_rate",
)


RETRIEVAL_RATE_FIELDS = (
    "mean_precision_at_k",
    "mean_recall_at_k",
    "mean_reciprocal_rank",
    "hit_rate",
)


# ==========================================
# VALIDATION HELPERS
# ==========================================

def number(value, field, maximum=None):

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):

        raise EvaluationLoadError(
            f"Invalid numeric field: {field}"
        )

    if maximum is not None and value > maximum:

        raise EvaluationLoadError(
            f"Value exceeds allowed range: {field}"
        )

    return float(value)


def count(value, field):

    result = number(value, field)

    if not result.is_integer():

        raise EvaluationLoadError(
            f"Invalid count: {field}"
        )

    return int(result)


def rate(value, field):

    return number(
        value,
        field,
        maximum=1,
    )


def require_mapping(value):

    if not isinstance(value, dict):

        raise EvaluationLoadError(
            "Expected a JSON object."
        )

    return value


def require_rows(value):

    if not isinstance(value, list) or not value:

        raise EvaluationLoadError(
            "Expected a non-empty benchmark list."
        )

    return [
        require_mapping(row)
        for row in value
    ]


# ==========================================
# REPORT LOADING
# ==========================================

class EvaluationLoader:

    def __init__(self, report_dir=None):

        self.report_dir = (
            Path(report_dir)
            if report_dir is not None
            else REPORT_DIR
        )

    def read_report(self, name):

        if name not in REPORT_PATHS:

            raise EvaluationLoadError(
                "Unknown evaluation report."
            )

        path = (
            self.report_dir
            / REPORT_PATHS[name]
        )

        try:

            return json.loads(
                path.read_text(encoding="utf-8")
            )

        except (OSError, ValueError) as error:

            raise EvaluationLoadError(
                f"Unable to load {name} report."
            ) from error

    # ======================================
    # GENERATION EVALUATION
    # ======================================

    def load_generation(self):

        report = require_mapping(
            self.read_report("generation")
        )

        summary = require_mapping(
            report["summary"]
        )

        config = require_mapping(
            report["configuration"]
        )

        completed = count(
            summary["completed_questions"],
            "completed_questions",
        )

        total = count(
            summary["total_questions"],
            "total_questions",
        )

        remaining = count(
            summary["remaining_questions"],
            "remaining_questions",
        )

        answerable = count(
            summary["answerable_questions"],
            "answerable_questions",
        )

        unsupported = count(
            summary["unsupported_questions"],
            "unsupported_questions",
        )

        if completed + remaining != total:

            raise EvaluationLoadError(
                "Inconsistent generation question counts."
            )

        if answerable + unsupported != completed:

            raise EvaluationLoadError(
                "Inconsistent question categories."
            )

        results = require_rows(
            report["results"]
        )

        if len(results) != completed:

            raise EvaluationLoadError(
                "Generation result count mismatch."
            )

        ids = [
            row["question_id"]
            for row in results
        ]

        if len(set(ids)) != len(ids):

            raise EvaluationLoadError(
                "Duplicate generation question IDs."
            )

        passed = sum(
            row["passed"] is True
            for row in results
        )

        metrics = {
            field: rate(summary[field], field)
            for field in GENERATION_RATE_FIELDS
        }

        if completed and not math.isclose(
            metrics["overall_pass_rate"],
            passed / completed,
            abs_tol=1e-6,
        ):

            raise EvaluationLoadError(
                "Generation pass rate mismatch."
            )

        return {
            "dataset": summary["dataset"],
            "dataset_version": summary["dataset_version"],
            "pipeline_version": summary["pipeline_version"],
            "model": config["llm_model"],
            "document_scope": config["document_scope"],
            "retrieval_method": config["retrieval_method"],
            "top_k": count(config["top_k"], "top_k"),
            "candidate_k": count(
                config["candidate_k"],
                "candidate_k",
            ),
            "total_questions": total,
            "completed_questions": completed,
            "remaining_questions": remaining,
            "answerable_questions": answerable,
            "unsupported_questions": unsupported,
            "passed_questions": passed,
            "recorded_execution_errors": count(
                summary["recorded_execution_errors"],
                "recorded_execution_errors",
            ),
            "mean_latency_seconds": number(
                summary["mean_latency_seconds"],
                "mean_latency_seconds",
            ),
            **metrics,
        }

    # ======================================
    # GENERATION ARCHITECTURE COMPARISON
    # ======================================

    def load_comparison(self):

        report = require_mapping(
            self.read_report("comparison")
        )

        rows = []

        for key, label in (
            ("dense_v1", "Dense V1"),
            ("hybrid_v2", "Hybrid V2"),
        ):

            architecture = require_mapping(
                report[key]
            )

            metrics = require_mapping(
                architecture["metrics"]
            )

            row = {
                "architecture": label,
                "total_questions": count(
                    metrics["total_questions"],
                    "total_questions",
                ),
            }

            for field in GENERATION_RATE_FIELDS:

                row[field] = rate(
                    metrics[field],
                    field,
                )

            for field in (
                "mean_latency_seconds",
                "median_latency_seconds",
                "p95_latency_seconds",
                "answerable_mean_latency_seconds",
                "unsupported_mean_latency_seconds",
            ):

                row[field] = number(
                    metrics[field],
                    field,
                )

            rows.append(row)

        compared = count(
            report["compared_questions"],
            "compared_questions",
        )

        if any(
            row["total_questions"] != compared
            for row in rows
        ):

            raise EvaluationLoadError(
                "Architecture question count mismatch."
            )

        return {
            "dataset": report["dataset"],
            "document_scope": report["document_scope"],
            "compared_questions": compared,
            "architectures": rows,
            "paired_latency_summary": {
                key: count(value, key)
                for key, value in
                report["paired_latency_summary"].items()
            },
            "limitations": [
                item
                for item in report["limitations"]
                if isinstance(item, str)
            ],
        }

    # ======================================
    # RETRIEVAL NORMALISATION
    # ======================================

    @staticmethod
    def normalise_retrieval(row):

        result = {
            "dataset": row["dataset"],
            "dataset_version": row["dataset_version"],
            "top_k": count(row["top_k"], "top_k"),
            "total_questions": count(
                row["total_questions"],
                "total_questions",
            ),
            "answerable_questions": count(
                row["answerable_questions"],
                "answerable_questions",
            ),
            "unanswerable_questions": count(
                row["unanswerable_questions"],
                "unanswerable_questions",
            ),
            "mean_latency_ms": number(
                row["mean_retrieval_latency_seconds"],
                "mean_retrieval_latency_seconds",
            ) * 1000,
        }

        if (
            result["answerable_questions"]
            + result["unanswerable_questions"]
            != result["total_questions"]
        ):

            raise EvaluationLoadError(
                "Inconsistent retrieval question counts."
            )

        for field in RETRIEVAL_RATE_FIELDS:

            result[field] = rate(
                row[field],
                field,
            )

        if "method" in row:

            result["method"] = str(row["method"])

        if "split" in row:

            result["split"] = str(row["split"])

        if "dense_weight" in row:

            result["dense_weight"] = rate(
                row["dense_weight"],
                "dense_weight",
            )

            result["sparse_weight"] = rate(
                row["sparse_weight"],
                "sparse_weight",
            )

            if not math.isclose(
                result["dense_weight"]
                + result["sparse_weight"],
                1.0,
                abs_tol=1e-8,
            ):

                raise EvaluationLoadError(
                    "Retrieval weights must sum to one."
                )

        return result

    # ======================================
    # RETRIEVAL REPORTS
    # ======================================

    def load_retrieval(self, name):

        if name not in (
            "validation",
            "reranking",
            "weighted",
            "architecture",
        ):

            raise EvaluationLoadError(
                "Unknown retrieval benchmark."
            )

        report = self.read_report(name)

        if name == "architecture":

            report = require_mapping(
                report
            )["results"]

        rows = require_rows(report)

        return [
            self.normalise_retrieval(row)
            for row in rows
        ]

    # ======================================
    # DASHBOARD DATA
    # ======================================

    def load_all(self):

        loaders = {
            "generation": self.load_generation,
            "comparison": self.load_comparison,
            "validation": lambda: self.load_retrieval(
                "validation"
            ),
            "reranking": lambda: self.load_retrieval(
                "reranking"
            ),
            "weighted": lambda: self.load_retrieval(
                "weighted"
            ),
            "architecture": lambda: self.load_retrieval(
                "architecture"
            ),
        }

        data = {}

        errors = {}

        for name, loader in loaders.items():

            try:

                data[name] = loader()

            except EvaluationLoadError as error:

                errors[name] = str(error)

            except (
                KeyError,
                TypeError,
                ValueError,
            ):

                errors[name] = (
                    f"Invalid schema in {name} report."
                )

        return {
            "reports": data,
            "errors": errors,
        }
