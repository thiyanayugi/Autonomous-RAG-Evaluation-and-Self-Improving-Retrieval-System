"""EvalRAG Streamlit dashboard."""
import os

import httpx
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EvalRAG Dashboard",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 EvalRAG — RAG Evaluation Dashboard")

# ── Sidebar: quick actions ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("Quick Actions")

    doc_path = st.text_input("Document Directory", placeholder="./data/")
    num_q = st.number_input("Questions to Generate", min_value=5, max_value=500, value=30)
    max_iter = st.number_input("Max Loop Iterations", min_value=1, max_value=10, value=3)

    if st.button("▶  Run Eval Loop", type="primary"):
        if not doc_path:
            st.error("Please enter a document directory path.")
        else:
            try:
                resp = httpx.post(
                    f"{API_BASE}/api/v1/run-loop",
                    params={
                        "doc_path": doc_path,
                        "num_questions": num_q,
                        "max_iterations": max_iter,
                    },
                    timeout=10.0,
                )
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Loop started! Task ID: `{data['task_id']}`")
                st.session_state["last_task_id"] = data["task_id"]
            except Exception as e:
                st.error(f"Failed to start loop: {e}")

    st.divider()
    if "last_task_id" in st.session_state:
        if st.button("🔄 Refresh Status"):
            try:
                resp = httpx.get(
                    f"{API_BASE}/api/v1/run-loop/{st.session_state['last_task_id']}/status",
                    timeout=5.0,
                )
                resp.raise_for_status()
                st.json(resp.json())
            except Exception as e:
                st.error(f"Status check failed: {e}")


# ── Main area: report ──────────────────────────────────────────────────────────
@st.cache_data(ttl=15)
def fetch_report(limit: int = 50) -> dict | None:
    try:
        resp = httpx.get(f"{API_BASE}/api/v1/report", params={"limit": limit}, timeout=10.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


report = fetch_report()

if report is None:
    st.warning("Could not connect to EvalRAG API. Is the server running?")
    st.code(f"uvicorn src.main:app --reload\n# API URL: {API_BASE}")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Runs", report["total_runs"])

completed = [r for r in report["runs"] if r["status"] == "completed"]
if completed:
    latest = completed[0]
    col2.metric(
        "Latest Precision@K",
        f"{(latest['avg_precision'] or 0):.2%}",
    )
    col3.metric(
        "Latest Faithfulness",
        f"{(latest['avg_faithfulness'] or 0):.2%}",
    )
    col4.metric(
        "Latest Relevance",
        f"{(latest['avg_relevance'] or 0):.2%}",
    )

st.divider()

# ── Metric Trends ──────────────────────────────────────────────────────────────
st.subheader("📈 Metric Trends")
trends = report["metric_trends"]
if trends["run_ids"]:
    import pandas as pd

    df_trends = pd.DataFrame(
        {
            "Run": [f"#{i+1}" for i in range(len(trends["run_ids"]))],
            "Precision@K": [v or 0 for v in trends["precision"]],
            "Faithfulness": [v or 0 for v in trends["faithfulness"]],
            "Answer Relevance": [v or 0 for v in trends["relevance"]],
        }
    ).set_index("Run")
    st.line_chart(df_trends, use_container_width=True)
else:
    st.info("No completed evaluation runs yet.")

# ── Failure Distribution ───────────────────────────────────────────────────────
col_fail, col_rec = st.columns(2)

with col_fail:
    st.subheader("🔴 Failure Distribution")
    fail_dist = report["failure_distribution"]
    if fail_dist:
        import pandas as pd

        df_fail = pd.DataFrame(fail_dist).rename(
            columns={
                "cluster_type": "Failure Type",
                "total_affected": "Total Queries Affected",
                "runs_present": "Runs Present",
            }
        )
        st.dataframe(df_fail, use_container_width=True, hide_index=True)
    else:
        st.success("No failure clusters detected.")

# ── Top Recommendations ────────────────────────────────────────────────────────
with col_rec:
    st.subheader("💡 Top Recommendations")
    top_recs = report["top_recommendations"]
    if top_recs:
        for rec in top_recs:
            priority = rec.get("priority", "medium")
            badge = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(priority, "⚪")
            with st.expander(f"{badge} {rec.get('title', 'Suggestion')}"):
                st.write(rec.get("description", ""))
                st.json(rec.get("config_change", {}))
                st.caption(
                    f"Estimated impact: **{rec.get('estimated_impact', 'unknown')}** "
                    f"| Recommended in {rec.get('recommended_count', 1)} run(s)"
                )
    else:
        st.info("Run an evaluation loop to get recommendations.")

# ── Run History Table ──────────────────────────────────────────────────────────
st.subheader("📋 Run History")
if report["runs"]:
    import pandas as pd

    df_runs = pd.DataFrame(
        [
            {
                "Run ID": r["run_id"][:8] + "…",
                "Created": r["created_at"][:19],
                "Status": r["status"],
                "Iter": r["iteration"],
                "Precision": f"{(r['avg_precision'] or 0):.2%}" if r["avg_precision"] else "—",
                "Faithfulness": f"{(r['avg_faithfulness'] or 0):.2%}" if r["avg_faithfulness"] else "—",
                "Relevance": f"{(r['avg_relevance'] or 0):.2%}" if r["avg_relevance"] else "—",
                "Top Failure": r["dominant_failure"] or "—",
                "Suggestions": r["num_suggestions"],
            }
            for r in report["runs"]
        ]
    )
    st.dataframe(df_runs, use_container_width=True, hide_index=True)
