from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

from api_client import APIClient, APIClientError

from metrics_parser import (
    MetricsSnapshot,
    MetricsParseError,
)


RAG_LABELS = {
    "success": "Success",
    "insufficient_context": "Insufficient context",
    "unverified_answer": "Unverified answer",
    "failed": "Failed",
}


LLM_LABELS = {
    "success": "Success",
    "server_error": "Server error",
    "client_error": "Client error",
    "rate_limited": "Rate limited",
    "failed": "Other failures",
}


STAGE_LABELS = {
    "retrieval": "Retrieval",
    "context_preparation": "Context preparation",
    "generation": "LLM generation",
    "validation": "Evidence validation",
}


OUTCOME_COLORS = {
    "Success": "#22c55e",
    "Insufficient context": "#64748b",
    "Unverified answer": "#f59e0b",
    "Failed": "#ef4444",
    "Server error": "#ef4444",
    "Client error": "#f97316",
    "Rate limited": "#a855f7",
    "Other failures": "#dc2626",
}


# ==========================================
# DISPLAY HELPERS
# ==========================================

def format_percentage(value):

    if value is None:
        return "N/A"

    return f"{value:.1f}%"


def format_latency(value):

    if value is None:
        return "N/A"

    if value < 1:

        return f"{value * 1000:.2f} ms"

    return f"{value:.2f} s"


def format_number(value):

    if value is None:
        return "N/A"

    return f"{value:,.2f}"


# ==========================================
# OUTCOME CHART
# ==========================================

def render_outcomes(outcomes, labels):

    rows = [
        {
            "Outcome": labels.get(key, key),
            "Requests": value,
        }
        for key, value in outcomes.items()
    ]

    frame = pd.DataFrame(rows)

    if frame["Requests"].sum() == 0:

        st.info(
            "No request observations are available yet."
        )

        return

    domain = frame["Outcome"].tolist()

    colors = [
        OUTCOME_COLORS.get(name, "#64748b")
        for name in domain
    ]

    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=5)
        .encode(
            x=alt.X(
                "Requests:Q",
                title="Logical requests",
                axis=alt.Axis(tickMinStep=1),
            ),
            y=alt.Y(
                "Outcome:N",
                sort="-x",
                title=None,
            ),
            color=alt.Color(
                "Outcome:N",
                scale=alt.Scale(
                    domain=domain,
                    range=colors,
                ),
                legend=None,
            ),
            tooltip=[
                "Outcome:N",
                "Requests:Q",
            ],
        )
        .properties(height=220)
    )

    st.altair_chart(
        chart,
        width="stretch",
    )


# ==========================================
# HTTP MONITORING
# ==========================================

def render_http(summary):

    http = summary["http"]

    st.subheader("HTTP Infrastructure")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "HTTP requests",
        f'{http["total_requests"]:,}',
    )

    col2.metric(
        "Active requests",
        http["active_requests"],
    )

    col3.metric(
        "Mean HTTP latency",
        format_latency(
            http["mean_latency_seconds"]
        ),
    )

    col4.metric(
        "Server error rate",
        format_percentage(
            http["server_error_rate"]
        ),
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Successful responses (2xx)",
        http["successful_requests"],
    )

    col2.metric(
        "Client errors (4xx)",
        http["client_errors"],
    )

    col3.metric(
        "Server errors (5xx)",
        http["server_errors"],
    )

    st.caption(
        "HTTP client errors can include expected "
        "validation failures and unmatched routes."
    )

    st.markdown("#### Endpoint performance")

    routes = summary["http_routes"]

    if not routes:

        st.info("No HTTP traffic recorded yet.")

        return

    frame = pd.DataFrame(routes)

    frame = frame.rename(columns={
        "method": "Method",
        "route": "Endpoint",
        "requests": "Requests",
        "client_errors": "Client errors",
        "server_errors": "Server errors",
        "mean_latency_ms": "Mean latency (ms)",
    })

    frame["Mean latency (ms)"] = (
        pd.to_numeric(frame["Mean latency (ms)"], errors="coerce").round(3)
    )

    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
    )


# ==========================================
# RAG MONITORING
# ==========================================

def render_rag(summary):

    rag = summary["rag"]

    st.subheader("RAG Intelligence Pipeline")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "RAG requests",
        rag["total_requests"],
    )

    col2.metric(
        "Answer success rate",
        format_percentage(
            rag["answer_success_rate"]
        ),
    )

    col3.metric(
        "Abstention rate",
        format_percentage(
            rag["abstention_rate"]
        ),
    )

    col4.metric(
        "Execution failure rate",
        format_percentage(
            rag["failure_rate"]
        ),
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean RAG latency",
        format_latency(
            rag["mean_latency_seconds"]
        ),
    )

    col2.metric(
        "Mean retrieved chunks",
        format_number(
            rag["mean_retrieved_chunks"]
        ),
    )

    col3.metric(
        "Mean citations",
        format_number(
            rag["mean_citations"]
        ),
    )

    st.caption(
        "Answer success indicates that an answer "
        "passed structural evidence and citation "
        "validation. It is not a factual accuracy score."
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Answer outcomes")

        render_outcomes(
            rag["outcomes"],
            RAG_LABELS,
        )

    with right:

        st.markdown("#### Pipeline latency")

        rows = [
            {
                "Stage": STAGE_LABELS[row["stage"]],
                "Mean latency (ms)": (
                    row["mean_latency_ms"]
                ),
                "Executions": row["executions"],
            }
            for row in summary["rag_stages"]
            if row["mean_latency_ms"] is not None
        ]

        if not rows:

            st.info(
                "No pipeline timing observations yet."
            )

        else:

            frame = pd.DataFrame(rows)

            chart = (
                alt.Chart(frame)
                .mark_bar(
                    color="#14b8a6",
                    cornerRadiusEnd=5,
                )
                .encode(
                    x=alt.X(
                        "Mean latency (ms):Q",
                        title="Mean latency (ms)",
                    ),
                    y=alt.Y(
                        "Stage:N",
                        title=None,
                        sort=list(
                            STAGE_LABELS.values()
                        ),
                    ),
                    tooltip=[
                        "Stage:N",
                        alt.Tooltip(
                            "Mean latency (ms):Q",
                            format=".3f",
                        ),
                        "Executions:Q",
                    ],
                )
                .properties(height=220)
            )

            st.altair_chart(
                chart,
                width="stretch",
            )

    st.markdown("#### Pipeline stage observations")

    stage_rows = [
        {
            "Stage": STAGE_LABELS[row["stage"]],
            "Executions": row["executions"],
            "Mean latency (ms)": (
                row["mean_latency_ms"]
            ),
        }
        for row in summary["rag_stages"]
    ]

    frame = pd.DataFrame(stage_rows)

    frame["Mean latency (ms)"] = (
        pd.to_numeric(frame["Mean latency (ms)"], errors="coerce").round(3)
    )

    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Stage timings include failed executions. "
        "Skipped stages produce no observations."
    )


# ==========================================
# LLM PROVIDER MONITORING
# ==========================================

def render_llm(summary):

    llm = summary["llm"]

    st.subheader("LLM Provider Reliability")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Logical generation calls",
        llm["total_requests"],
    )

    col2.metric(
        "Provider success rate",
        format_percentage(
            llm["success_rate"]
        ),
    )

    col3.metric(
        "Rate-limit rate",
        format_percentage(
            llm["rate_limit_rate"]
        ),
    )

    col4.metric(
        "Provider failure rate",
        format_percentage(
            llm["failure_rate"]
        ),
    )

    st.metric(
        "Mean provider latency",
        format_latency(
            llm["mean_latency_seconds"]
        ),
    )

    render_outcomes(
        llm["outcomes"],
        LLM_LABELS,
    )

    st.caption(
        "One logical generation call may contain "
        "multiple SDK retry attempts. Latency includes "
        "retry delays. Individual attempts and token "
        "consumption are not currently measured."
    )


# ==========================================
# OPERATIONS CENTRE
# ==========================================

def render_operations(client: APIClient):

    st.header("Operations Centre")

    st.caption(
        "Live application observability powered "
        "by Prometheus."
    )

    st.button(
        "Refresh metrics",
        key="refresh_operations_metrics",
    )

    health_available = False

    try:

        client.health_check()

        health_available = True

    except APIClientError:

        pass

    if health_available:

        st.success(
            "Backend health check passed."
        )

    else:

        st.warning(
            "Backend health check failed. "
            "Monitoring data may still be available."
        )

    try:

        raw_metrics = client.get_metrics()

        snapshot = MetricsSnapshot(raw_metrics)

        summary = snapshot.summary()

    except (
        APIClientError,
        MetricsParseError,
    ) as error:

        st.error(str(error))

        return

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    st.caption(
        f"Last snapshot: {timestamp}"
    )

    st.info(
        "Metrics are cumulative for the current "
        "backend process and reset when it restarts. "
        "N/A indicates that no observations exist."
    )

    st.divider()

    render_http(summary)

    st.divider()

    render_rag(summary)

    st.divider()

    render_llm(summary)

    st.divider()

    with st.expander("Monitoring methodology"):

        st.markdown(
            """
- HTTP metrics measure completed application requests.
- RAG outcomes distinguish answers, abstentions and failures.
- Provider metrics measure logical generation calls.
- Mean latency is calculated from histogram sums and counts.
- Operational success is not equivalent to evaluated accuracy.
- Prometheus scraping requests are excluded from HTTP metrics.
            """
        )
