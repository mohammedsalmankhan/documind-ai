from functools import lru_cache

import math

from sentence_transformers import CrossEncoder

from app.retrieval.vector_index import SearchResult


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def get_reranking_model():
    """Load and cache the local cross-encoder model."""

    return CrossEncoder(
        MODEL_NAME,
        device="cpu",
        model_kwargs={
            "attn_implementation": "eager",
        },
    )


class CrossEncoderReranker:
    """Rerank retrieved documents using joint relevance."""

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 10,
    ) -> list[SearchResult]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not results:
            return []

        model = get_reranking_model()

        pairs = [
            (query, result.document.page_content)
            for result in results
        ]

        scores = model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False,
        )

        if len(scores) != len(results):
            raise RuntimeError(
                "Unexpected number of reranking scores."
            )

        reranked = []

        for result, score in zip(results, scores):

            score = float(score)

            if not math.isfinite(score):
                raise RuntimeError(
                    "Invalid reranking score for chunk "
                    f"{result.document.metadata.get('chunk_id')}"
                )

            reranked.append(
                SearchResult(
                    document=result.document,
                    score=score,
                )
            )

        reranked.sort(
            key=lambda result: result.score,
            reverse=True,
        )

        return reranked[:top_k]
