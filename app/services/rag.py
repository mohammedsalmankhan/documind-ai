import json
import logging
import math
import time

from app.retrieval.weighted_hybrid_retriever import (
    WeightedHybridRetriever,
)

from app.services.llm import GeminiLLM

from app.services.evidence_prompts import (
    EVIDENCE_SYSTEM_PROMPT,
)

from app.services.evidence_parser import (
    EvidenceResponseError,
    parse_evidence_response,
    validate_grounded_response,
)

from app.core.metrics import (
    RAG_REQUESTS,
    RAG_REQUEST_DURATION,
    RAG_STAGE_DURATION,
    RAG_RETRIEVED_CHUNKS,
    RAG_CITATIONS,
)


logger = logging.getLogger(__name__)


NO_ANSWER = (
    "I cannot answer this question based "
    "on the available documents."
)


def elapsed_ms(start: float) -> float:

    return round(
        (time.perf_counter() - start) * 1000,
        3,
    )


def log_event(
    event: str,
    start: float,
    **fields,
):

    logger.info(
        event,
        extra={
            "event": event,
            "duration_ms": elapsed_ms(start),
            **fields,
        },
    )


class RAGService:

    def __init__(self):

        self.retriever = WeightedHybridRetriever(
            candidate_k=20,
            rrf_constant=60,
            dense_weight=0.5,
            sparse_weight=0.5,
        )

        self.llm = GeminiLLM()

    @staticmethod
    def abstain(
        question: str,
        status: str = "insufficient_context",
    ) -> dict:

        return {
            "question": question,
            "answer": NO_ANSWER,
            "sources": [],
            "status": status,
        }

    def ask(
        self,
        question: str,
        top_k: int = 10,
        document_id: str | None = None,
    ) -> dict:

        start = time.perf_counter()

        outcome = "failed"

        try:

            result = self._execute_pipeline(
                question=question,
                top_k=top_k,
                document_id=document_id,
            )

            outcome = result["status"]

            RAG_CITATIONS.observe(
                len(result["sources"])
            )

            log_event(
                "rag_request_completed",
                start,
                outcome=outcome,
                citation_count=len(
                    result["sources"]
                ),
                top_k=top_k,
                document_scoped=(
                    document_id is not None
                ),
            )

            return result

        except Exception as error:

            outcome = "failed"

            logger.error(
                "rag_request_failed",
                extra={
                    "event": "rag_request_failed",
                    "duration_ms": elapsed_ms(start),
                    "error_type": type(error).__name__,
                },
            )

            raise

        finally:

            RAG_REQUESTS.labels(
                outcome=outcome
            ).inc()

            RAG_REQUEST_DURATION.labels(
                outcome=outcome
            ).observe(
                time.perf_counter() - start
            )

    def _execute_pipeline(
        self,
        question: str,
        top_k: int,
        document_id: str | None,
    ) -> dict:

        if not question.strip():

            raise ValueError(
                "Question cannot be empty."
            )

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive."
            )

        retrieval_options = {
            "top_k": top_k
        }

        if document_id is not None:

            retrieval_options["document_id"] = (
                document_id
            )

        # ==================================
        # STAGE 1: HYBRID RETRIEVAL
        # ==================================

        retrieval_start = time.perf_counter()

        with RAG_STAGE_DURATION.labels(
            stage="retrieval"
        ).time():

            results = self.retriever.search(
                question,
                **retrieval_options,
            )

        RAG_RETRIEVED_CHUNKS.observe(
            len(results)
        )

        log_event(
            "rag_retrieval_completed",
            retrieval_start,
            retrieved_count=len(results),
            top_k=top_k,
            document_scoped=(
                document_id is not None
            ),
        )

        if not results:

            return self.abstain(question)

        # ==================================
        # STAGE 2: CONTEXT PREPARATION
        # ==================================

        context_start = time.perf_counter()

        with RAG_STAGE_DURATION.labels(
            stage="context_preparation"
        ).time():

            context_parts = []

            sources = []

            for index, result in enumerate(
                results,
                start=1,
            ):

                document = result.document

                metadata = document.metadata

                if (
                    document_id is not None
                    and metadata.get("document_id")
                    != document_id
                ):

                    raise RuntimeError(
                        "Document scope violation."
                    )

                if not math.isfinite(
                    float(result.score)
                ):

                    raise RuntimeError(
                        "Invalid retrieval score."
                    )

                citation_id = f"S{index}"

                filename = (
                    metadata.get("filename")
                    or metadata["source"]
                )

                source = {
                    "citation_id": citation_id,
                    "source": filename,
                    "page": metadata["page"],
                    "chunk_id": metadata["chunk_id"],
                    "score": round(
                        float(result.score),
                        6,
                    ),
                }

                sources.append(source)

                context_parts.append({
                    "citation_id": citation_id,
                    "content": document.page_content,
                })

            prompt = json.dumps(
                {
                    "question": question,
                    "document_context": context_parts,
                },
                ensure_ascii=False,
            )

        log_event(
            "rag_context_prepared",
            context_start,
            retrieved_count=len(context_parts),
        )

        # ==================================
        # STAGE 3: LLM GENERATION
        # ==================================

        generation_start = time.perf_counter()

        with RAG_STAGE_DURATION.labels(
            stage="generation"
        ).time():

            raw_response = self.llm.generate(
                prompt=prompt,
                system_instruction=(
                    EVIDENCE_SYSTEM_PROMPT
                ),
                json_mode=True,
            )

        log_event(
            "rag_generation_completed",
            generation_start,
        )

        # ==================================
        # STAGE 4: EVIDENCE VALIDATION
        # ==================================

        validation_start = time.perf_counter()

        with RAG_STAGE_DURATION.labels(
            stage="validation"
        ).time():

            result = self._validate_response(
                question=question,
                raw_response=raw_response,
                sources=sources,
            )

        log_event(
            "rag_validation_completed",
            validation_start,
            outcome=result["status"],
            citation_count=len(result["sources"]),
        )

        return result

    def _validate_response(
        self,
        question: str,
        raw_response: str,
        sources: list,
    ) -> dict:

        try:

            assessment = parse_evidence_response(
                raw_response
            )

        except EvidenceResponseError:

            return self.abstain(
                question,
                status="unverified_answer",
            )

        if assessment.evidence_status in {
            "partial",
            "insufficient",
        }:

            return self.abstain(question)

        allowed_citations = {
            source["citation_id"]
            for source in sources
        }

        if not validate_grounded_response(
            assessment,
            allowed_citations,
        ):

            return self.abstain(
                question,
                status="unverified_answer",
            )

        cited_ids = set(
            assessment.citation_ids
        )

        cited_sources = [
            source
            for source in sources
            if source["citation_id"] in cited_ids
        ]

        return {
            "question": question,
            "answer": assessment.answer,
            "sources": cited_sources,
            "status": "success",
        }
