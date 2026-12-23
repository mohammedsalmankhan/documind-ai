
import pytest

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    hit_at_k,
    mean,
)


# ==========================================
# PRECISION TESTS
# ==========================================

def test_precision_perfect():

    assert precision_at_k(
        ["A", "B", "C"],
        {"A", "B", "C"},
        3,
    ) == 1.0


def test_precision_partial():

    assert precision_at_k(
        ["A", "B", "C", "D", "E"],
        {"A", "C", "D", "F"},
        5,
    ) == pytest.approx(0.6)


def test_precision_no_relevant_results():

    assert precision_at_k(
        ["A", "B"],
        {"C", "D"},
        2,
    ) == 0.0


def test_precision_fewer_results_than_k():

    assert precision_at_k(
        ["A", "B"],
        {"A", "B"},
        4,
    ) == 0.5


# ==========================================
# RECALL TESTS
# ==========================================

def test_recall_perfect():

    assert recall_at_k(
        ["A", "B", "C"],
        {"A", "B"},
        3,
    ) == 1.0


def test_recall_partial():

    assert recall_at_k(
        ["A", "B", "C"],
        {"A", "C", "D", "E"},
        3,
    ) == 0.5


def test_recall_empty_relevant_set():

    assert recall_at_k(
        ["A", "B"],
        set(),
        2,
    ) == 0.0


# ==========================================
# RECIPROCAL RANK TESTS
# ==========================================

def test_reciprocal_rank_first():

    assert reciprocal_rank(
        ["A", "B", "C"],
        {"A"},
    ) == 1.0


def test_reciprocal_rank_second():

    assert reciprocal_rank(
        ["A", "B", "C"],
        {"B"},
    ) == 0.5


def test_reciprocal_rank_no_match():

    assert reciprocal_rank(
        ["A", "B", "C"],
        {"D"},
    ) == 0.0


# ==========================================
# HIT RATE TESTS
# ==========================================

def test_hit_at_k_success():

    assert hit_at_k(
        ["A", "B", "C"],
        {"B"},
        2,
    ) == 1.0


def test_hit_at_k_failure():

    assert hit_at_k(
        ["A", "B", "C"],
        {"C"},
        2,
    ) == 0.0


# ==========================================
# MEAN TESTS
# ==========================================

def test_mean():

    assert mean(
        [1.0, 0.5, 0.0]
    ) == 0.5


def test_mean_empty():

    assert mean([]) == 0.0


# ==========================================
# EDGE CASES
# ==========================================

@pytest.mark.parametrize(
    "metric",
    [
        precision_at_k,
        recall_at_k,
        hit_at_k,
    ],
)
def test_invalid_k(metric):

    with pytest.raises(ValueError):

        metric(
            ["A"],
            {"A"},
            0,
        )


def test_duplicate_retrieved_chunks():

    assert precision_at_k(
        ["A", "A", "B"],
        {"A"},
        3,
    ) == pytest.approx(1 / 3)
