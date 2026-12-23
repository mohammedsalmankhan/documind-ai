from dataclasses import dataclass

from langchain_core.documents import Document

from app.services.embeddings import (
    embed_text,
    embed_documents,
)
from app.retrieval.similarity import cosine_similarity


@dataclass
class SearchResult:
    document: Document
    score: float


class VectorIndex:

    def __init__(self):
        self.documents: list[Document] = []
        self.vectors: list[list[float]] = []

    def add_documents(
        self,
        documents: list[Document],
    ) -> None:

        if not documents:
            return

        texts = [
            document.page_content
            for document in documents
        ]

        vectors = embed_documents(texts)

        self.documents.extend(documents)
        self.vectors.extend(vectors)

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[SearchResult]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not self.documents:
            return []

        query_vector = embed_text(query)

        results = []

        for document, vector in zip(
            self.documents,
            self.vectors,
        ):

            score = cosine_similarity(
                query_vector,
                vector,
            )

            results.append(
                SearchResult(
                    document=document,
                    score=score,
                )
            )

        results.sort(
            key=lambda result: result.score,
            reverse=True,
        )

        return results[:top_k]

    def count(self) -> int:
        return len(self.documents)