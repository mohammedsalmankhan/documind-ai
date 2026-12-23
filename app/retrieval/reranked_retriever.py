from app.retrieval.weighted_hybrid_retriever import (
    WeightedHybridRetriever,
)
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_index import SearchResult


class RerankedHybridRetriever:
    """Two-stage hybrid retrieval and semantic reranking."""

    def __init__(
        self,
        candidate_k: int = 20,
    ):

        if candidate_k <= 0:
            raise ValueError(
                "candidate_k must be positive."
            )

        self.candidate_k = candidate_k

        self.retriever = WeightedHybridRetriever(
            candidate_k=candidate_k,
            rrf_constant=60,
            dense_weight=0.5,
            sparse_weight=0.5,
        )

        self.reranker = CrossEncoderReranker()

    def search(
        self,
        query: str,
        top_k: int = 10,
        document_id: str | None = None,
    ) -> list[SearchResult]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        candidates = self.retriever.search(
            query=query,
            top_k=max(top_k, self.candidate_k),
            document_id=document_id,
        )

        return self.reranker.rerank(
            query=query,
            results=candidates,
            top_k=top_k,
        )
