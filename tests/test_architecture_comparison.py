import math

import pytest

from evaluation.compare_architectures import (
    percentile,
    percentage_change,
    select_results,
    calculate_metrics,
    compare_architectures,
)


def make_result(
    question_id="Q01",
    answerable=True,
    passed=True,
    latency=1.0,
):

    return {
        "question_id": question_id,
        "answerable": answerable,

        "status": (
            "success"
            if answerable
            else "insufficient_context"
        ),

        "answer_match": (
            passed if answerable else None
        ),

        "citation_hit": (
            passed if answerable else None
        ),

        "abstained": (
            passed if not answerable else False
        ),

        "passed": passed,
        "latency_seconds": latency,
    }


# ==========================================
# PERCENTILE TESTS
# ==========================================


def test_percentile_minimum():

    assert percentile([4, 1, 3, 2], 0) == 1


def test_percentile_maximum():

    assert percentile([4, 1, 3, 2], 100) == 4


def test_percentile_interpolation():

    assert percentile(
        [1, 2, 3, 4], 95
    ) == pytest.approx(3.85)


def test_percentile_empty_values():

    with pytest.raises(ValueError):
        percentile([], 95)


def test_percentile_invalid_range():

    with pytest.raises(ValueError):
        percentile([1, 2, 3], 101)


# ==========================================
# PERCENTAGE CHANGE TESTS
# ==========================================


def test_percentage_increase():

    assert percentage_change(
        2.0, 3.0
    ) == pytest.approx(50.0)


def test_percentage_decrease():

    assert percentage_change(
        4.0, 3.0
    ) == pytest.approx(-25.0)


def test_percentage_no_change():

    assert percentage_change(
        5.0, 5.0
    ) == 0.0


def test_percentage_zero_baseline():

    assert percentage_change(
        0.0, 5.0
    ) is None


# ==========================================
# RESULT SELECTION TESTS
# ==========================================


def test_select_results_preserves_requested_order():

    report = {
        "results": [
            make_result("Q02"),
            make_result("Q01"),
        ]
    }

    selected = select_results(
        report, ["Q01", "Q02"]
    )

    assert [
        result["question_id"]
        for result in selected
    ] == ["Q01", "Q02"]


def test_select_results_excludes_other_questions():

    report = {
        "results": [
            make_result("Q01"),
            make_result("Q17"),
        ]
    }

    selected = select_results(
        report, ["Q01"]
    )

    assert len(selected) == 1
    assert selected[0]["question_id"] == "Q01"


def test_select_results_missing_question():

    report = {
        "results": [
            make_result("Q01"),
        ]
    }

    with pytest.raises(
        ValueError, match="Missing questions"
    ):
        select_results(
            report, ["Q01", "Q02"]
        )


def test_select_results_duplicate_question():

    report = {
        "results": [
            make_result("Q01"),
            make_result("Q01"),
        ]
    }

    with pytest.raises(
        ValueError, match="Duplicate result"
    ):
        select_results(
            report, ["Q01"]
        )


def test_select_results_execution_error():

    result = make_result()

    result["status"] = "execution_error"

    with pytest.raises(
        ValueError, match="Incomplete benchmark"
    ):
        select_results(
            {"results": [result]},
            ["Q01"],
        )


def test_select_results_negative_latency():

    result = make_result(latency=-1.0)

    with pytest.raises(
        ValueError, match="Invalid latency"
    ):
        select_results(
            {"results": [result]},
            ["Q01"],
        )


def test_select_results_nonfinite_latency():

    for latency in (
        math.nan,
        math.inf,
        -math.inf,
    ):

        result = make_result(
            latency=latency
        )

        with pytest.raises(
            ValueError, match="Invalid latency"
        ):
            select_results(
                {"results": [result]},
                ["Q01"],
            )


# ==========================================
# METRIC CALCULATION TESTS
# ==========================================


def test_metrics_perfect_results():

    results = [
        make_result("Q01"),
        make_result(
            "Q02", answerable=False
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics["overall_pass_rate"] == 1.0
    assert metrics["answer_match_rate"] == 1.0
    assert metrics["citation_hit_rate"] == 1.0
    assert metrics["abstention_accuracy"] == 1.0


def test_metrics_partial_failure():

    results = [
        make_result("Q01", passed=True),
        make_result("Q02", passed=False),
        make_result(
            "Q03",
            answerable=False,
            passed=True,
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics["overall_pass_rate"] == (
        pytest.approx(2 / 3)
    )

    assert metrics["answer_match_rate"] == 0.5
    assert metrics["citation_hit_rate"] == 0.5
    assert metrics["supported_answer_pass_rate"] == 0.5
    assert metrics["abstention_accuracy"] == 1.0


def test_metrics_no_answerable_questions():

    results = [
        make_result(
            "Q01", answerable=False
        )
    ]

    metrics = calculate_metrics(results)

    assert metrics["answer_match_rate"] is None
    assert metrics["citation_hit_rate"] is None
    assert metrics["abstention_accuracy"] == 1.0


def test_metrics_no_unsupported_questions():

    metrics = calculate_metrics([
        make_result("Q01")
    ])

    assert metrics["abstention_accuracy"] is None

    assert (
        metrics["unsupported_mean_latency_seconds"]
        is None
    )


def test_metrics_empty_results():

    with pytest.raises(
        ValueError, match="No evaluation results"
    ):
        calculate_metrics([])


def test_metrics_latency_statistics():

    results = [
        make_result("Q01", latency=1.0),
        make_result("Q02", latency=2.0),
        make_result("Q03", latency=3.0),
        make_result(
            "Q04",
            answerable=False,
            latency=4.0,
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics["mean_latency_seconds"] == 2.5
    assert metrics["median_latency_seconds"] == 2.5

    assert metrics["p95_latency_seconds"] == (
        pytest.approx(3.85)
    )

    assert metrics["min_latency_seconds"] == 1.0
    assert metrics["max_latency_seconds"] == 4.0

    assert (
        metrics["answerable_mean_latency_seconds"]
        == 2.0
    )

    assert (
        metrics["unsupported_mean_latency_seconds"]
        == 4.0
    )


# ==========================================

# SYNTHETIC REPORT INTEGRATION TESTS
# ==========================================

import hashlib
import json
import importlib


@pytest.fixture
def synthetic_comparison(tmp_path, monkeypatch):
    module = importlib.import_module(
        "evaluation.compare_architectures"
    )

    questions = []
    dense_results = []
    hybrid_results = []

    for number in range(1, 21):
        question_id = f"Q{number:02d}"
        answerable = number <= 14
        document = "other" if number == 17 else "orion"
        filename = f"synthetic_{document}.pdf"

        question = {
            "id": question_id,
            "document": document,
            "question": f"Fictional test question {number}?",
            "answerable": answerable,
            "expected_answer": (
                f"Synthetic answer {number}"
                if answerable else None
            ),
        }

        questions.append(question)

        for results, latency in (
            (dense_results, 2.0),
            (hybrid_results, float(number % 3 + 1)),
        ):
            result = make_result(
                question_id=question_id,
                answerable=answerable,
                passed=True,
                latency=latency,
            )

            result.update({
                "question": question["question"],
                "document": filename,
                "expected_answer": question["expected_answer"],
            })

            results.append(result)

    dataset = {
        "dataset_name": "Synthetic CI Dataset",
        "version": "1.0.0",
        "documents": {
            "orion": {"filename": "synthetic_orion.pdf"},
            "other": {"filename": "synthetic_other.pdf"},
        },
        "questions": questions,
    }

    dataset_path = tmp_path / "dataset.json"
    dense_path = tmp_path / "dense.json"
    hybrid_path = tmp_path / "hybrid.json"

    dataset_path.write_text(json.dumps(dataset))

    fingerprint = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    summary = {
        "dataset": dataset["dataset_name"],
        "dataset_version": dataset["version"],
        "top_k": 10,
        "min_score": 0.35,
    }

    dense_path.write_text(json.dumps({
        "summary": summary,
        "results": dense_results,
    }))

    hybrid_path.write_text(json.dumps({
        "summary": summary,
        "configuration": {
            "dataset_sha256": fingerprint,
            "document_scope": "orion_only",
        },
        "results": hybrid_results,
    }))

    monkeypatch.setattr(module, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(module, "DENSE_REPORT", dense_path)
    monkeypatch.setattr(module, "HYBRID_REPORT", hybrid_path)

    return module.compare_architectures()


def test_synthetic_comparison_matches_question_scope(
    synthetic_comparison,
):
    report = synthetic_comparison

    assert report["compared_questions"] == 19
    assert report["document_scope"] == "orion_only"
    assert "Q17" not in report["question_ids"]
    assert len(report["paired_results"]) == 19


def test_synthetic_comparison_quality_metrics(
    synthetic_comparison,
):
    for architecture in ("dense_v1", "hybrid_v2"):
        metrics = synthetic_comparison[architecture]["metrics"]

        assert metrics["total_questions"] == 19
        assert metrics["answerable_questions"] == 14
        assert metrics["unsupported_questions"] == 5
        assert metrics["overall_pass_rate"] == 1.0
        assert metrics["answer_match_rate"] == 1.0
        assert metrics["citation_hit_rate"] == 1.0
        assert metrics["abstention_accuracy"] == 1.0


def test_synthetic_comparison_latency_accounting(
    synthetic_comparison,
):
    report = synthetic_comparison
    summary = report["paired_latency_summary"]

    assert summary == {
        "hybrid_faster": 6,
        "dense_faster": 6,
        "equal_latency": 7,
    }

    for result in report["paired_results"]:
        expected = (
            result["hybrid_latency_seconds"]
            - result["dense_latency_seconds"]
        )

        assert result[
            "latency_difference_seconds"
        ] == pytest.approx(expected)

    assert report["hybrid_v2"]["metrics"][
        "mean_latency_seconds"
    ] == pytest.approx(2.0)
