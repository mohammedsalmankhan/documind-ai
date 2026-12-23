
from collections.abc import Sequence


def precision_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    top_k = retrieved[:k]

    hits = len(
        set(top_k).intersection(relevant)
    )

    return hits / k


def recall_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant:
        return 0.0

    top_k = retrieved[:k]

    hits = len(
        set(top_k).intersection(relevant)
    )

    return hits / len(relevant)


def reciprocal_rank(
    retrieved: Sequence[str],
    relevant: set[str],
) -> float:

    for rank, chunk_id in enumerate(
        retrieved,
        start=1,
    ):

        if chunk_id in relevant:

            return 1.0 / rank

    return 0.0


def hit_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    top_k = retrieved[:k]

    return float(
        bool(
            set(top_k).intersection(relevant)
        )
    )


def mean(values: Sequence[float]) -> float:

    if not values:
        return 0.0

    return sum(values) / len(values)
