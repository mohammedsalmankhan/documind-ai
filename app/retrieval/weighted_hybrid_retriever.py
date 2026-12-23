from app.retrieval.postgres_retriever import PostgresRetriever
from app.retrieval.sparse_retriever import SparseRetriever
from app.retrieval.vector_index import SearchResult


class WeightedHybridRetriever:
    """Hybrid retrieval using weighted reciprocal rank fusion."""

    def __init__(
        self,
        candidate_k: int = 20,
        rrf_constant: int = 60,
        dense_weight: float = 0.3,
        sparse_weight: float = 0.7,
    ):

        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive.")

        if rrf_constant <= 0:
            raise ValueError("rrf_constant must be positive.")

        if not 0 <= dense_weight <= 1:
            raise ValueError("Invalid dense weight.")

        if not 0 <= sparse_weight <= 1:
            raise ValueError("Invalid sparse weight.")

        if abs(dense_weight + sparse_weight - 1.0) > 1e-8:
            raise ValueError("Weights must sum to 1.")

        self.dense = PostgresRetriever()
        self.sparse = SparseRetriever()

        self.candidate_k = candidate_k
        self.rrf_constant = rrf_constant
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    @staticmethod
    def document_key(result: SearchResult):

        metadata = result.document.metadata

        return (
            metadata.get("document_id")
            or metadata["source"],
            metadata["page"],
            metadata["chunk_id"],
        )

    def search(
        self,
        query: str,
        top_k: int = 4,
        document_id: str | None = None,
    ) -> list[SearchResult]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        candidate_k = max(
            top_k,
            self.candidate_k,
        )

        rankings = []

        if self.dense_weight > 0:

            rankings.append((
                self.dense.search(
                    query=query,
                    top_k=candidate_k,
                    document_id=document_id,
                ),
                self.dense_weight,
            ))

        if self.sparse_weight > 0:

            rankings.append((
                self.sparse.search(
                    query=query,
                    top_k=candidate_k,
                    document_id=document_id,
                ),
                self.sparse_weight,
            ))

        fused_scores = {}
        documents = {}

        for results, weight in rankings:

            seen = set()

            for rank, result in enumerate(
                results,
                start=1,
            ):

                key = self.document_key(result)

                if key in seen:
                    continue

                seen.add(key)

                documents[key] = result.document

                contribution = weight / (
                    self.rrf_constant + rank
                )

                fused_scores[key] = (
                    fused_scores.get(key, 0.0)
                    + contribution
                )

        ranked_keys = sorted(
            fused_scores,
            key=lambda key: (
                -fused_scores[key],
                key,
            ),
        )

        return [
            SearchResult(
                document=documents[key],
                score=fused_scores[key],
            )
            for key in ranked_keys[:top_k]
        ]
