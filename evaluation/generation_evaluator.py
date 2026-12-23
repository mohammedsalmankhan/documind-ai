import json
import re
import time
import unicodedata

from pathlib import Path

from app.services.rag import RAGService


class GenerationEvaluator:

    def __init__(
        self,
        dataset_path: str | Path,
    ):
        self.dataset = json.loads(
            Path(dataset_path).read_text(
                encoding="utf-8"
            )
        )

        self.rag = RAGService()

    @staticmethod
    def normalize(text: str) -> str:

        text = unicodedata.normalize(
            "NFKC",
            text,
        ).casefold()

        text = text.replace(",", "")

        return " ".join(text.split())

    def check_answer(
        self,
        answer: str,
        variants: list[str],
    ) -> bool:

        normalized_answer = self.normalize(answer)

        for variant in variants:

            normalized_variant = self.normalize(variant)

            if not normalized_variant:
                continue

            pattern = (
                r"(?<!\w)"
                + re.escape(normalized_variant)
                + r"(?!\w)"
            )

            if re.search(pattern, normalized_answer):
                return True

        return False

    def evaluate_question(
        self,
        item: dict,
        top_k: int = 10,
    ) -> dict:

        document = self.dataset["documents"][
            item["document"]
        ]

        start = time.perf_counter()

        try:

            response = self.rag.ask(
                question=item["question"],
                top_k=top_k,
                document_id=document["document_id"],
            )

        except Exception as error:

            return {
                "question_id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "status": "execution_error",
                "error_type": type(error).__name__,
                "error": str(error),
                "latency_seconds": round(
                    time.perf_counter() - start,
                    4,
                ),
            }

        latency = time.perf_counter() - start

        answer = response["answer"]
        sources = response["sources"]
        status = response["status"]

        abstained = (
            status in {
                "insufficient_context",
                "unverified_answer",
            }
            and not sources
        )

        expected_chunks = set(
            item["relevant_chunks"]
        )

        cited_chunks = {
            source["chunk_id"]
            for source in sources
            if source["source"] == document["filename"]
        }

        if item["answerable"]:

            answer_match = (
                status == "success"
                and self.check_answer(
                    answer,
                    item["answer_variants"],
                )
            )

            citation_hit = bool(
                cited_chunks.intersection(
                    expected_chunks
                )
            )

            passed = answer_match and citation_hit

        else:

            answer_match = None
            citation_hit = None
            passed = abstained

        return {
            "question_id": item["id"],
            "question": item["question"],
            "document": document["filename"],
            "answerable": item["answerable"],
            "expected_answer": item["expected_answer"],
            "generated_answer": answer,
            "status": status,
            "sources": sources,
            "answer_match": answer_match,
            "citation_hit": citation_hit,
            "abstained": abstained,
            "passed": passed,
            "latency_seconds": round(latency, 4),
        }

    def evaluate(
        self,
        top_k: int = 10,
        question_ids: list[str] | None = None,
        delay_seconds: float = 5.0,
    ) -> dict:

        if not 1 <= top_k <= 10:
            raise ValueError("Invalid Top K.")

        if delay_seconds < 0:
            raise ValueError("Invalid delay.")

        questions = self.dataset["questions"]

        if question_ids is not None:

            selected_ids = set(question_ids)

            valid_ids = {
                item["id"] for item in questions
            }

            if not selected_ids.issubset(valid_ids):
                raise ValueError("Unknown question ID.")

            questions = [
                item for item in questions
                if item["id"] in selected_ids
            ]

        results = []

        for index, item in enumerate(questions):

            result = self.evaluate_question(
                item=item,
                top_k=top_k,
            )

            results.append(result)

            print(
                item["id"],
                result["status"],
                f'{result["latency_seconds"]:.2f}s',
                "PASS" if result.get("passed") else "FAIL",
            )

            if result["status"] == "execution_error":

                print(
                    "Evaluation stopped:",
                    result["error_type"],
                )

                break

            if index < len(questions) - 1:
                time.sleep(delay_seconds)

        completed = [
            result for result in results
            if result["status"] != "execution_error"
        ]

        summary = self.calculate_metrics(completed)

        summary.update({
            "dataset": self.dataset["dataset_name"],
            "dataset_version": self.dataset["version"],
            "pipeline_version": "hybrid_generation_v2",
            "top_k": top_k,
            "planned_questions": len(questions),
            "attempted_questions": len(results),
            "execution_errors": (
                len(results) - len(completed)
            ),
        })

        return {
            "summary": summary,
            "results": results,
        }

    @staticmethod
    def calculate_metrics(results: list[dict]) -> dict:

        completed = [
            result for result in results
            if result["status"] != "execution_error"
        ]

        answerable = [
            result for result in completed
            if result["answerable"]
        ]

        unsupported = [
            result for result in completed
            if not result["answerable"]
        ]

        def rate(items, key):

            if not items:
                return None

            return sum(
                bool(item[key])
                for item in items
            ) / len(items)

        return {
            "completed_questions": len(completed),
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
                completed, "passed"
            ),
            "mean_latency_seconds": (
                sum(
                    result["latency_seconds"]
                    for result in completed
                ) / len(completed)
                if completed else None
            ),
        }

    @staticmethod
    def save_report(
        report: dict,
        output_path: str | Path,
    ):

        path = Path(output_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = path.with_suffix(".tmp")

        temporary_path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        temporary_path.replace(path)

        print("\nReport saved to:", path)
