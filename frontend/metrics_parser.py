import math

from prometheus_client.parser import (
    text_string_to_metric_families,
)


RAG_OUTCOMES = (
    "success",
    "insufficient_context",
    "unverified_answer",
    "failed",
)


LLM_OUTCOMES = (
    "success",
    "server_error",
    "client_error",
    "rate_limited",
    "failed",
)


RAG_STAGES = (
    "retrieval",
    "context_preparation",
    "generation",
    "validation",
)


class MetricsParseError(Exception):
    """Raised when monitoring data is invalid."""


class MetricsSnapshot:

    def __init__(self, raw_metrics: str):

        if not raw_metrics.strip():

            raise MetricsParseError(
                "Metrics data is empty."
            )

        try:

            self.samples = [
                sample
                for family in text_string_to_metric_families(
                    raw_metrics
                )
                for sample in family.samples
            ]

        except (ValueError, TypeError) as error:

            raise MetricsParseError(
                "Unable to parse Prometheus metrics."
            ) from error

        required = {
            "documind_http_requests_in_progress",
            "documind_rag_requests_total",
            "documind_llm_requests_total",
        }

        available = {
            sample.name
            for sample in self.samples
        }

        if not required.issubset(available):

            raise MetricsParseError(
                "Required DocuMind metrics are missing."
            )

        for sample in self.samples:

            if sample.name.startswith("documind_"):

                if (
                    not math.isfinite(sample.value)
                    or sample.value < 0
                ):

                    raise MetricsParseError(
                        "Invalid DocuMind metric value."
                    )

    def select(self, name: str, **labels):

        return [
            sample
            for sample in self.samples
            if sample.name == name
            and all(
                sample.labels.get(key) == value
                for key, value in labels.items()
            )
        ]

    def total(self, name: str, **labels) -> float:

        return sum(
            sample.value
            for sample in self.select(
                name,
                **labels,
            )
        )

    def histogram_mean(
        self,
        name: str,
        **labels,
    ) -> float | None:

        count = self.total(
            f"{name}_count",
            **labels,
        )

        if count == 0:

            return None

        duration = self.total(
            f"{name}_sum",
            **labels,
        )

        return duration / count

    @staticmethod
    def percentage(
        numerator: float,
        denominator: float,
    ) -> float | None:

        if denominator == 0:

            return None

        return numerator / denominator * 100

    def http_summary(self) -> dict:

        requests = self.select(
            "documind_http_requests_total"
        )

        total = sum(
            sample.value
            for sample in requests
        )

        successful = sum(
            sample.value
            for sample in requests
            if sample.labels.get(
                "status_code", ""
            ).startswith("2")
        )

        client_errors = sum(
            sample.value
            for sample in requests
            if sample.labels.get(
                "status_code", ""
            ).startswith("4")
        )

        server_errors = sum(
            sample.value
            for sample in requests
            if sample.labels.get(
                "status_code", ""
            ).startswith("5")
        )

        return {
            "total_requests": int(total),
            "successful_requests": int(successful),
            "client_errors": int(client_errors),
            "server_errors": int(server_errors),
            "server_error_rate": self.percentage(
                server_errors,
                total,
            ),
            "active_requests": int(
                self.total(
                    "documind_http_requests_in_progress"
                )
            ),
            "mean_latency_seconds": (
                self.histogram_mean(
                    "documind_http_request_duration_seconds"
                )
            ),
        }

    def http_routes(self) -> list:

        grouped = {}

        for sample in self.select(
            "documind_http_requests_total"
        ):

            method = sample.labels["method"]

            route = sample.labels["route"]

            status = sample.labels["status_code"]

            key = (method, route)

            if key not in grouped:

                grouped[key] = {
                    "method": method,
                    "route": route,
                    "requests": 0,
                    "client_errors": 0,
                    "server_errors": 0,
                }

            row = grouped[key]

            row["requests"] += int(sample.value)

            if status.startswith("4"):

                row["client_errors"] += int(
                    sample.value
                )

            elif status.startswith("5"):

                row["server_errors"] += int(
                    sample.value
                )

        for row in grouped.values():

            latency = self.histogram_mean(
                "documind_http_request_duration_seconds",
                method=row["method"],
                route=row["route"],
            )

            row["mean_latency_ms"] = (
                None
                if latency is None
                else latency * 1000
            )

        return sorted(
            grouped.values(),
            key=lambda row: (
                -row["requests"],
                row["route"],
                row["method"],
            ),
        )

    def rag_summary(self) -> dict:

        outcomes = {
            outcome: int(
                self.total(
                    "documind_rag_requests_total",
                    outcome=outcome,
                )
            )
            for outcome in RAG_OUTCOMES
        }

        total = sum(outcomes.values())

        abstentions = (
            outcomes["insufficient_context"]
            + outcomes["unverified_answer"]
        )

        return {
            "total_requests": total,
            "outcomes": outcomes,
            "answer_success_rate": self.percentage(
                outcomes["success"],
                total,
            ),
            "abstention_rate": self.percentage(
                abstentions,
                total,
            ),
            "failure_rate": self.percentage(
                outcomes["failed"],
                total,
            ),
            "mean_latency_seconds": (
                self.histogram_mean(
                    "documind_rag_request_duration_seconds"
                )
            ),
            "mean_retrieved_chunks": (
                self.histogram_mean(
                    "documind_rag_retrieved_chunks"
                )
            ),
            "mean_citations": (
                self.histogram_mean(
                    "documind_rag_citations"
                )
            ),
        }

    def rag_stages(self) -> list:

        rows = []

        for stage in RAG_STAGES:

            count = self.total(
                "documind_rag_stage_duration_seconds_count",
                stage=stage,
            )

            latency = self.histogram_mean(
                "documind_rag_stage_duration_seconds",
                stage=stage,
            )

            rows.append({
                "stage": stage,
                "executions": int(count),
                "mean_latency_ms": (
                    None
                    if latency is None
                    else latency * 1000
                ),
            })

        return rows

    def llm_summary(self) -> dict:

        outcomes = {
            outcome: int(
                self.total(
                    "documind_llm_requests_total",
                    outcome=outcome,
                )
            )
            for outcome in LLM_OUTCOMES
        }

        total = sum(outcomes.values())

        return {
            "total_requests": total,
            "outcomes": outcomes,
            "success_rate": self.percentage(
                outcomes["success"],
                total,
            ),
            "rate_limit_rate": self.percentage(
                outcomes["rate_limited"],
                total,
            ),
            "failure_rate": self.percentage(
                total - outcomes["success"],
                total,
            ),
            "mean_latency_seconds": (
                self.histogram_mean(
                    "documind_llm_request_duration_seconds"
                )
            ),
        }

    def summary(self) -> dict:

        return {
            "http": self.http_summary(),
            "http_routes": self.http_routes(),
            "rag": self.rag_summary(),
            "rag_stages": self.rag_stages(),
            "llm": self.llm_summary(),
        }
