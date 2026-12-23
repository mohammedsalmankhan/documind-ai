import altair as alt
import pandas as pd
import streamlit as st

from evaluation_loader import EvaluationLoader


RATE_LABELS = {
    "answer_match_rate": "Answer match",
    "citation_hit_rate": "Citation hit",  # nosec B105
    "supported_answer_pass_rate": "Supported answer pass",
    "abstention_accuracy": "Abstention accuracy",  # nosec B105
    "overall_pass_rate": "Overall pass rate",
}


RETRIEVAL_LABELS = {
    "mean_precision_at_k": "Precision",
    "mean_recall_at_k": "Recall",
    "mean_reciprocal_rank": "MRR",
    "hit_rate": "Hit rate",
}


METHOD_LABELS = {
    "dense": "Dense",
    "sparse": "Sparse",
    "equal_hybrid": "Equal hybrid",
    "weighted_hybrid": "Weighted hybrid",
    "reranked_hybrid": "Reranked hybrid",
    "hybrid_c10": "Hybrid C10",
    "hybrid_c20": "Hybrid C20",
}


def method_label(value):

    return METHOD_LABELS.get(
        value,
        value.replace("_", " ").title(),
    )


def percentage(value):

    return f"{value * 100:.2f}%"


def render_rate_chart(rows, category):

    frame = pd.DataFrame(rows)

    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X(
                "Value:Q",
                title="Score (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            y=alt.Y(
                f"{category}:N",
                title=None,
            ),
            color=alt.Color(
                "Metric:N",
                title="Metric",
            ),
            yOffset="Metric:N",
            tooltip=[
                f"{category}:N",
                "Metric:N",
                alt.Tooltip("Value:Q", format=".2f"),
            ],
        )
        .properties(
            height=max(200, len(frame) * 17)
        )
    )

    st.altair_chart(
        chart,
        width="stretch",
    )


def render_latency_chart(rows):

    frame = pd.DataFrame(rows)

    chart = (
        alt.Chart(frame)
        .mark_bar(
            color="#14b8a6",
            cornerRadiusEnd=4,
        )
        .encode(
            x=alt.X(
                "Latency:Q",
                title="Mean latency (ms)",
            ),
            y=alt.Y(
                "Method:N",
                sort="-x",
                title=None,
            ),
            tooltip=[
                "Method:N",
                alt.Tooltip(
                    "Latency:Q",
                    format=".2f",
                ),
            ],
        )
        .properties(height=240)
    )

    st.altair_chart(
        chart,
        width="stretch",
    )


# ==========================================
# GENERATION EVALUATION
# ==========================================

def render_generation(data):

    st.subheader("Controlled Generation Evaluation")

    cols = st.columns(4)

    cols[0].metric(
        "Questions passed",
        f'{data["passed_questions"]}/{data["completed_questions"]}',
    )

    cols[1].metric(
        "Overall pass rate",
        percentage(data["overall_pass_rate"]),
    )

    cols[2].metric(
        "Abstention accuracy",
        percentage(data["abstention_accuracy"]),
    )

    cols[3].metric(
        "Mean evaluation latency",
        f'{data["mean_latency_seconds"]:.2f} s',
    )

    cols = st.columns(4)

    cols[0].metric(
        "Answerable questions",
        data["answerable_questions"],
    )

    cols[1].metric(
        "Unsupported questions",
        data["unsupported_questions"],
    )

    cols[2].metric(
        "Remaining questions",
        data["remaining_questions"],
    )

    cols[3].metric(
        "Historical execution errors",
        data["recorded_execution_errors"],
    )

    rows = [
        {
            "Evaluation": "Hybrid V2",
            "Metric": label,
            "Value": data[field] * 100,
        }
        for field, label in RATE_LABELS.items()
    ]

    render_rate_chart(rows, "Evaluation")

    with st.expander("Evaluation configuration"):

        st.json({
            "dataset": data["dataset"],
            "dataset_version": data["dataset_version"],
            "pipeline_version": data["pipeline_version"],
            "model": data["model"],
            "document_scope": data["document_scope"],
            "retrieval_method": data["retrieval_method"],
            "top_k": data["top_k"],
            "candidate_k": data["candidate_k"],
        })

    st.info(
        "These results describe a controlled evaluation "
        "dataset, not general production accuracy. "
        "Citation matching is not a complete factual "
        "entailment assessment."
    )


# ==========================================
# ARCHITECTURE COMPARISON
# ==========================================

def render_comparison(data):

    st.subheader("Dense V1 vs Hybrid V2")

    st.caption(
        f'{data["compared_questions"]} matched questions '
        f'| Scope: {data["document_scope"]}'
    )

    rows = []

    for architecture in data["architectures"]:

        for field, label in RATE_LABELS.items():

            rows.append({
                "Architecture": architecture["architecture"],
                "Metric": label,
                "Value": architecture[field] * 100,
            })

    render_rate_chart(rows, "Architecture")

    st.markdown("#### Latency comparison")

    latency_rows = []

    for row in data["architectures"]:

        latency_rows.append({
            "Architecture": row["architecture"],
            "Mean (s)": row["mean_latency_seconds"],
            "Median (s)": row["median_latency_seconds"],
            "P95 (s)": row["p95_latency_seconds"],
            "Answerable mean (s)": (
                row["answerable_mean_latency_seconds"]
            ),
            "Unsupported mean (s)": (
                row["unsupported_mean_latency_seconds"]
            ),
        })

    frame = pd.DataFrame(latency_rows)

    st.dataframe(
        frame.round(3),
        hide_index=True,
        width="stretch",
    )

    cols = st.columns(3)

    paired = data["paired_latency_summary"]

    cols[0].metric(
        "Hybrid faster",
        paired["hybrid_faster"],
    )

    cols[1].metric(
        "Dense faster",
        paired["dense_faster"],
    )

    cols[2].metric(
        "Equal latency",
        paired["equal_latency"],
    )

    with st.expander("Experimental limitations"):

        for limitation in data["limitations"]:

            st.write("-", limitation)


# ==========================================
# RETRIEVAL BENCHMARKS
# ==========================================

def render_retrieval_table(rows):

    frame = pd.DataFrame([
        {
            "Method": row["label"],
            "Top K": row["top_k"],
            "Precision (%)": (
                row["mean_precision_at_k"] * 100
            ),
            "Recall (%)": (
                row["mean_recall_at_k"] * 100
            ),
            "MRR": row["mean_reciprocal_rank"],
            "Hit rate (%)": row["hit_rate"] * 100,
            "Latency (ms)": row["mean_latency_ms"],
        }
        for row in rows
    ])

    st.dataframe(
        frame.round(3),
        hide_index=True,
        width="stretch",
    )


def render_retrieval_benchmark(rows):

    if not rows:

        st.info("No matching benchmark observations.")

        return

    selected_metrics = st.multiselect(
        "Quality metrics",
        options=list(RETRIEVAL_LABELS),
        default=[
            "mean_recall_at_k",
            "hit_rate",
        ],
        format_func=lambda key: RETRIEVAL_LABELS[key],
        key="metrics_" + st.session_state.get(
            "evaluation_benchmark",
            "validation",
        ),
    )

    chart_rows = [
        {
            "Method": row["label"],
            "Metric": RETRIEVAL_LABELS[field],
            "Value": row[field] * 100,
        }
        for row in rows
        for field in selected_metrics
    ]

    if chart_rows:

        render_rate_chart(chart_rows, "Method")

    st.markdown("#### Retrieval latency")

    render_latency_chart([
        {
            "Method": row["label"],
            "Latency": row["mean_latency_ms"],
        }
        for row in rows
    ])

    st.markdown("#### Benchmark results")

    render_retrieval_table(rows)


def render_validation(rows):

    st.subheader("Held-out Query Validation")

    st.caption(
        "Retrieval quality measured on held-out "
        "research-document questions."
    )

    best = max(
        rows,
        key=lambda row: row["mean_recall_at_k"],
    )

    cols = st.columns(3)

    cols[0].metric(
        "Highest recall configuration",
        method_label(best["method"]),
    )

    cols[1].metric(
        "Evidence recall",
        percentage(best["mean_recall_at_k"]),
    )

    cols[2].metric(
        "Hit rate",
        percentage(best["hit_rate"]),
    )

    render_retrieval_benchmark([
        {
            **row,
            "label": method_label(row["method"]),
        }
        for row in rows
    ])

    st.caption(
        "Validation results informed architecture "
        "selection and are not a fully independent "
        "final test set."
    )


def render_reranking(rows):

    st.subheader("Cross-encoder Reranking")

    splits = sorted({
        row["split"]
        for row in rows
    })

    selected = st.selectbox(
        "Dataset split",
        splits,
        index=(
            splits.index("validation")
            if "validation" in splits
            else 0
        ),
    )

    filtered = [
        row for row in rows
        if row["split"] == selected
    ]

    render_retrieval_benchmark([
        {
            **row,
            "label": method_label(row["method"]),
        }
        for row in filtered
    ])

    baseline = next(
        (
            row for row in filtered
            if row["method"] == "equal_hybrid"
        ),
        None,
    )

    reranked = next(
        (
            row for row in filtered
            if row["method"] == "reranked_hybrid"
        ),
        None,
    )

    if baseline and reranked:

        cols = st.columns(2)

        if baseline["mean_latency_ms"] > 0:

            multiplier = (
                reranked["mean_latency_ms"]
                / baseline["mean_latency_ms"]
            )

            cols[0].metric(
                "Reranking latency multiplier",
                f"{multiplier:.2f}x",
            )

        recall_change = (
            reranked["mean_recall_at_k"]
            - baseline["mean_recall_at_k"]
        ) * 100

        cols[1].metric(
            "Recall change",
            f"{recall_change:+.2f} pp",
        )


def render_weighted(rows):

    st.subheader("Hybrid Weight Optimisation")

    st.caption(
        "Development-set experiments comparing "
        "dense and sparse retrieval weights."
    )

    render_retrieval_benchmark([
        {
            **row,
            "label": (
                f'Dense {row["dense_weight"]:.0%} / '
                f'Sparse {row["sparse_weight"]:.0%}'
            ),
        }
        for row in rows
    ])


def render_architecture(rows):

    st.subheader("Retrieval Architecture and Top K")

    top_k_values = sorted({
        row["top_k"]
        for row in rows
    })

    selected = st.selectbox(
        "Top K",
        top_k_values,
        index=len(top_k_values) - 1,
    )

    filtered = [
        row for row in rows
        if row["top_k"] == selected
    ]

    render_retrieval_benchmark([
        {
            **row,
            "label": method_label(row["method"]),
        }
        for row in filtered
    ])


# ==========================================
# EVALUATION LAB
# ==========================================

def render_evaluation_lab():

    st.header("Evaluation Lab")

    st.caption(
        "Research benchmarks, quantitative evaluation "
        "and retrieval architecture experiments."
    )

    st.button(
        "Reload evaluation reports",
        key="reload_evaluation_reports",
    )

    result = EvaluationLoader().load_all()

    reports = result["reports"]

    errors = result["errors"]

    st.caption(
        f"{len(reports)} of 6 evaluation reports available."
    )

    if errors:

        with st.expander("Unavailable reports"):

            for name, error in errors.items():

                st.warning(f"{name}: {error}")

    if not reports:

        st.info("No evaluation reports are available.")

        return

    sections = {
        "generation": (
            "Generation evaluation",
            render_generation,
        ),
        "comparison": (
            "Architecture comparison",
            render_comparison,
        ),
        "validation": (
            "Retrieval validation",
            render_validation,
        ),
        "reranking": (
            "Cross-encoder reranking",
            render_reranking,
        ),
        "weighted": (
            "Weight optimisation",
            render_weighted,
        ),
        "architecture": (
            "Top K experiments",
            render_architecture,
        ),
    }

    selected = st.selectbox(
        "Evaluation benchmark",
        options=[
            name for name in sections
            if name in reports
        ],
        format_func=lambda name: sections[name][0],
        key="evaluation_benchmark",
    )

    st.divider()

    renderer = sections[selected][1]

    renderer(reports[selected])

    st.divider()

    st.caption(
        "Offline evaluation reports. Viewing this page "
        "does not execute new retrieval experiments "
        "or consume LLM API quota."
    )
