"""Phase 6: Streamlit demo app for AI Customer Voice Copilot.

Three tabs:
1. Insights: KPI cards, sentiment/rating trend, top issues chart, and weekly digest.
2. Try it live: Paste a review -> see structured tags and policy-grounded reply
   (with mandatory ESCALATE_TO_HUMAN flag and per-session live API usage cap).
3. Experiments: Prompt & model comparison tables, confusion matrix heatmaps,
   failure analysis, and 30-review reply rubric summary.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.reply_drafter import (
    DEFAULT_POLICY_PATH,
    GeminiReplyCaller,
    MockReplyCaller,
    draft_reply,
    load_policy_doc,
)
from src.schema import ReplyDraft, ReviewTag
from src.tagger import (
    DEFAULT_CACHE_DB,
    DEFAULT_MODEL,
    DiskTagCache,
    GeminiCaller,
    LLMCaller,
    MockTaggerCaller,
    load_prompt,
    tag_single_review,
)

load_dotenv()

MAX_LIVE_CALLS_PER_SESSION = 10
MAX_REVIEW_CHARS = 1000

PRESET_REVIEWS: dict[str, str] = {
    "Custom / Clear": "",
    "Packaging Leak (Medium)": (
        "Half the bottle leaked into the cardboard box because the cap wasn't sealed properly."
    ),
    "Skin Reaction (High / Escalate)": (
        "Immediate burning sensation and red itchy hives on my cheeks within 10 minutes. Unsafe!"
    ),
    "Mixed Hinglish Delivery": (
        "Serum acha hai for dry sensitive skin par delivery bahut slow thi, two weeks lag gaye."
    ),
    "Out-of-Policy Question (Escalate)": (
        "I love the oat cleanser texture—is the salicylic acid toner safe to use during pregnancy?"
    ),
    "Pure Positive Praise": (
        "Ordered during the weekend sale and glad I did. Leaves my skin plump and hydrated without feeling greasy."
    ),
}


def resolve_api_key() -> str | None:
    """Resolve Gemini API key from Streamlit secrets first, then environment."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip() and "your-gemini-api-key" not in str(secret_key):
            return str(secret_key).strip()
    except Exception:
        pass
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and "your-gemini-api-key" not in env_key:
        return env_key
    return None


@st.cache_data(show_spinner=False)
def load_clean_reviews() -> pd.DataFrame:
    path = Path("data/processed/reviews_clean.csv")
    if path.exists():
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df.dropna(subset=["date"]).copy()
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_labeled_sample() -> pd.DataFrame:
    path = Path("data/labeled_sample.csv")
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_weekly_payload() -> tuple[dict[str, Any] | None, bool]:
    """Load latest live weekly metrics JSON or fall back to mock dry-run metrics."""
    live_path = Path("data/processed/weekly_metrics_latest.json")
    mock_path = Path("data/processed/weekly_metrics_mock.json")
    if live_path.exists():
        return json.loads(live_path.read_text(encoding="utf-8")), False
    if mock_path.exists():
        return json.loads(mock_path.read_text(encoding="utf-8")), True
    return None, True


def parse_markdown_table(md_text: str, header_prefix: str) -> pd.DataFrame:
    """Extract a Markdown pipe table starting with header_prefix into a DataFrame."""
    lines = md_text.splitlines()
    start_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith(header_prefix):
            start_idx = i
            break
    if start_idx is None:
        return pd.DataFrame()

    table_lines: list[str] = []
    for line in lines[start_idx:]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        table_lines.append(stripped)

    if len(table_lines) < 3:
        return pd.DataFrame()

    headers = [c.strip() for c in table_lines[0].strip("|").split("|")]
    rows = []
    for raw in table_lines[2:]:
        cells = [c.strip() for c in raw.strip("|").split("|")]
        if len(cells) == len(headers):
            rows.append(cells)
    return pd.DataFrame(rows, columns=headers)


def load_experiment_artifacts() -> dict[str, Any]:
    """Load live experiment log & figures if available, else mock verification outputs."""
    live_log = Path("docs/experiment_log.md")
    mock_log = Path("docs/experiment_log_mock.md")

    use_live = live_log.exists() and "_Pending Phase 2/3_" not in live_log.read_text(encoding="utf-8")
    log_path = live_log if use_live else mock_log
    is_mock = not use_live

    log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    runs_df = parse_markdown_table(log_text, "| Run | Model | Prompt |")
    per_field_df = parse_markdown_table(log_text, "| Run | issue_type Acc / F1 |")

    fig_dir = Path("docs/figures") if use_live else Path("docs/figures/mock")
    figures = sorted(fig_dir.glob("confusion_matrix_*.png")) if fig_dir.exists() else []

    fail_csv = (
        Path("data/processed/failure_analysis.csv")
        if use_live
        else Path("data/processed/eval_mock/failure_analysis.csv")
    )
    failure_df = pd.read_csv(fail_csv) if fail_csv.exists() else pd.DataFrame()

    rec_lines: list[str] = []
    if "## Model Comparison Recommendation" in log_text:
        section = log_text.split("## Model Comparison Recommendation", 1)[1]
        section = section.split("## ", 1)[0]
        rec_lines = [ln.strip() for ln in section.strip().splitlines() if ln.strip()]

    reply_md_path = (
        Path("docs/reply_evaluation.md")
        if Path("docs/reply_evaluation.md").exists()
        else Path("docs/reply_evaluation_mock.md")
    )
    reply_md_text = reply_md_path.read_text(encoding="utf-8") if reply_md_path.exists() else ""
    reply_rubric_df = parse_markdown_table(reply_md_text, "| Dimension |")

    return {
        "is_mock": is_mock,
        "runs_df": runs_df,
        "per_field_df": per_field_df,
        "figures": figures,
        "failure_df": failure_df,
        "recommendation": rec_lines,
        "reply_rubric_df": reply_rubric_df,
    }


def analyze_single_review(
    review_text: str,
    product_name: str,
    prompt_version: str,
    model: str,
    use_live_api: bool,
    api_key: str | None,
) -> tuple[ReviewTag, ReplyDraft, dict[str, Any]]:
    """Tag one review and draft a policy-grounded reply (live Gemini or offline demo)."""
    template, prompt_hash = load_prompt(prompt_version)
    tag_caller: LLMCaller = GeminiCaller(api_key=api_key) if use_live_api else MockTaggerCaller()
    cache_db = DEFAULT_CACHE_DB if use_live_api else Path("data/cache/mock_tagger_cache.db")
    cache = DiskTagCache(cache_db)

    tag_result = asyncio.run(
        tag_single_review(
            review_id="LIVE-DEMO",
            review_text=review_text,
            caller=tag_caller,
            template=template,
            prompt_hash=prompt_hash,
            prompt_version=prompt_version,
            model=model,
            cache=cache,
        )
    )
    if tag_result.tag is None:
        raise RuntimeError(f"Tagging failed: {tag_result.metrics.error}")

    reply_caller = GeminiReplyCaller(api_key=api_key) if use_live_api else MockReplyCaller()
    draft = draft_reply(
        review_text=review_text,
        tag=tag_result.tag,
        caller=reply_caller,
        model=model,
        product_name=product_name,
    )
    meta = {
        "mode": "Live Gemini API" if use_live_api else "Demo Sample Mode (Offline)",
        "cache_hit": tag_result.metrics.cache_hit,
        "latency_ms": tag_result.metrics.latency_ms,
        "cost_usd": tag_result.metrics.cost_usd,
    }
    return tag_result.tag, draft, meta


def render_insights_tab() -> None:
    st.subheader("Customer Voice Insights")
    clean_df = load_clean_reviews()
    labeled_df = load_labeled_sample()
    weekly_payload, is_mock_weekly = load_weekly_payload()

    if weekly_payload:
        m = weekly_payload["metrics"]
        exec_rep = weekly_payload["executive_report"]
        if is_mock_weekly:
            st.caption(
                "Showing precomputed weekly digest (`weekly_metrics_mock.json`). "
                "Run `python3 -m src.report` with `GEMINI_API_KEY` to refresh with live synthesis."
            )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cleaned Reviews (90d)", f"{len(clean_df):,}" if not clean_df.empty else "-")
        c2.metric(
            "Latest 7-Day Volume",
            f"{m['total_reviews']['current']:,}",
            delta=f"{m['total_reviews']['delta_pct']:+.1f}% vs prior 7d",
        )
        c3.metric(
            "Positive Share (7d)",
            f"{m['sentiment']['positive_pct']:.1f}%",
            delta=f"{m['sentiment_trend']['positive_share_delta_pp']:+.1f} pp",
        )
        c4.metric(
            "High-Urgency Escalations",
            f"{m['high_urgency']['current_count']}",
            delta=f"{m['high_urgency']['delta']:+d} vs prior 7d",
            delta_color="inverse",
        )

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Top Complaint Issue Types (Latest 7 Days)")
            issues_df = pd.DataFrame(m["top_issue_types"])
            if not issues_df.empty:
                chart_df = issues_df.set_index("issue_type")[["count"]]
                st.bar_chart(chart_df, horizontal=True)
            elif not labeled_df.empty:
                st.bar_chart(labeled_df["issue_type"].value_counts(), horizontal=True)

        with col_right:
            st.markdown("#### Review Volume & Rating Trend (90 Days)")
            if not clean_df.empty:
                daily = (
                    clean_df.groupby(clean_df["date"].dt.date)
                    .agg(reviews=("review_id", "count"), avg_rating=("rating", "mean"))
                    .sort_index()
                )
                st.line_chart(daily[["avg_rating"]])
                st.caption("Daily average star rating across 3,086 cleaned D2C skincare reviews.")

        st.markdown(f"#### {exec_rep['headline']}")
        for idx, b in enumerate(exec_rep["bullets"], start=1):
            st.markdown(
                f"{idx}. **{b['theme']}:** {b['insight']} — **Suggested action:** {b['suggested_action']}"
            )
    else:
        st.info("No weekly report metrics found yet. Run `python3 -m src.report --mock` to generate insights.")
        if not labeled_df.empty:
            st.bar_chart(labeled_df["issue_type"].value_counts(), horizontal=True)


def render_try_it_live_tab(
    prompt_version: str,
    model: str,
    use_live_api: bool,
    api_key: str | None,
) -> None:
    st.subheader("Try It Live: Triage + Policy-Grounded Reply")

    if "live_calls_used" not in st.session_state:
        st.session_state["live_calls_used"] = 0

    preset_name = st.selectbox("Load an example review", list(PRESET_REVIEWS.keys()))
    default_text = PRESET_REVIEWS[preset_name]

    col_prod, col_btn = st.columns([2, 1])
    with col_prod:
        product_name = st.selectbox(
            "Product",
            [
                "Vitamin C Brightening Serum",
                "Niacinamide Barrier Cream",
                "Gentle Oat Cleanser",
                "Mineral SPF 50 Dew Drops",
                "Salicylic Acid Clearing Toner",
                "Rosehip Night Recovery Oil",
            ],
        )

    review_input = st.text_area(
        "Paste a customer review",
        value=default_text,
        height=120,
        max_chars=MAX_REVIEW_CHARS,
        placeholder="Paste a customer review (English, Hinglish, mixed, or safety complaint)...",
    )

    remaining = max(0, MAX_LIVE_CALLS_PER_SESSION - st.session_state["live_calls_used"])
    cap_reached = use_live_api and remaining <= 0
    if cap_reached:
        st.warning(
            f"Session cap reached ({MAX_LIVE_CALLS_PER_SESSION} live API calls). "
            "Switch to Demo Sample Mode in the sidebar to continue testing without API cost."
        )

    with col_btn:
        st.write("")
        st.write("")
        run_clicked = st.button(
            "Analyze & Draft Reply",
            type="primary",
            disabled=cap_reached or not review_input.strip(),
            use_container_width=True,
        )

    if run_clicked and review_input.strip():
        with st.spinner("Tagging review and drafting policy-grounded reply..."):
            tag, draft, meta = analyze_single_review(
                review_text=review_input.strip(),
                product_name=product_name,
                prompt_version=prompt_version,
                model=model,
                use_live_api=use_live_api,
                api_key=api_key,
            )
            if use_live_api and not meta["cache_hit"]:
                st.session_state["live_calls_used"] += 1

        t1, t2, t3 = st.columns(3)
        t1.metric("Issue Type", tag.issue_type)
        t2.metric("Sentiment", tag.sentiment)
        t3.metric("Urgency", tag.urgency.upper())
        st.markdown(f"**One-line summary:** {tag.summary}")
        st.caption(
            f"Mode: {meta['mode']} | Prompt: `{prompt_version}` | Model: `{model}` | "
            f"Cache hit: `{meta['cache_hit']}` | Latency: `{meta['latency_ms']:.1f} ms` | Cost: `${meta['cost_usd']:.6f}`"
        )

        st.divider()
        if draft.status == "ESCALATE_TO_HUMAN":
            st.error(f"**ESCALATE_TO_HUMAN** — {draft.escalation_reason}")
            st.markdown(f"**Suggested Holding Guidance:**\n\n{draft.reply_text}")
        else:
            st.success("**READY TO SEND** (Policy-Grounded Draft)")
            st.markdown(draft.reply_text)

        if draft.cited_policy_sections:
            st.caption("Cited Policy Sections: " + ", ".join(draft.cited_policy_sections))

    with st.expander("View Brand Policy Document passed to the prompt (`docs/faq_policy.md`)"):
        if DEFAULT_POLICY_PATH.exists():
            st.markdown(load_policy_doc())


def render_experiments_tab() -> None:
    st.subheader("Prompt & Model Evaluation Experiments")
    st.caption(
        "Prototype evaluated on a 200-row hand-labelled sample (`data/labeled_sample.csv`)."
    )
    art = load_experiment_artifacts()

    if art["is_mock"]:
        st.info(
            "Displaying offline `--mock` dry-run verification tables (`docs/experiment_log_mock.md`). "
            "Run `python3 -m src.evaluate --mode suite` with `GEMINI_API_KEY` to populate live Gemini benchmark metrics."
        )

    if not art["runs_df"].empty:
        st.markdown("#### Prompt & Model Comparison")
        st.dataframe(art["runs_df"], use_container_width=True, hide_index=True)

    if not art["per_field_df"].empty:
        st.markdown("#### Per-Field Accuracy & Macro-F1 Breakdown")
        st.dataframe(art["per_field_df"], use_container_width=True, hide_index=True)

    if art["recommendation"]:
        st.markdown("#### Accuracy vs Cost Recommendation")
        for line in art["recommendation"]:
            st.markdown(line)

    if art["figures"]:
        st.markdown("#### Confusion Matrix Heatmaps")
        selected_fig = st.selectbox(
            "Select evaluation run",
            art["figures"],
            format_func=lambda p: p.stem.replace("confusion_matrix_", ""),
        )
        st.image(str(selected_fig), use_container_width=True)

    if not art["failure_df"].empty:
        st.markdown(f"#### Failure Analysis ({len(art['failure_df'])} Sampled Wrong Predictions)")
        st.dataframe(art["failure_df"], use_container_width=True, hide_index=True)

    if not art["reply_rubric_df"].empty:
        st.markdown("#### Reply Drafter Rubric Scores (30 Reviews, 1–5 Scale)")
        st.dataframe(art["reply_rubric_df"], use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="AI Customer Voice Copilot",
        page_icon="🧴",
        layout="wide",
    )
    st.title("AI Customer Voice Copilot")
    st.caption(
        "AuraDew Botanics (D2C Skincare) — Automated review triage, grounded replies, and weekly insights."
    )

    api_key = resolve_api_key()
    if "live_calls_used" not in st.session_state:
        st.session_state["live_calls_used"] = 0

    with st.sidebar:
        st.header("Copilot Settings")
        mode_options = (
            ["Live Gemini API", "Demo Sample Mode (Offline)"]
            if api_key
            else ["Demo Sample Mode (Offline)"]
        )
        selected_mode = st.radio("Inference Mode", mode_options)
        use_live_api = selected_mode == "Live Gemini API" and api_key is not None

        if use_live_api:
            remaining = max(0, MAX_LIVE_CALLS_PER_SESSION - st.session_state["live_calls_used"])
            st.success(f"Live API connected ({remaining}/{MAX_LIVE_CALLS_PER_SESSION} session calls left)")
        else:
            st.info(
                "Offline Demo Mode active (zero API cost). "
                "Add `GEMINI_API_KEY` to `.env` or Streamlit Secrets for live Gemini calls."
            )

        prompt_version = st.selectbox("Prompt Version", ["v3", "v2", "v1"], index=0)
        model = st.selectbox(
            "Gemini Model",
            ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"],
            index=0,
        )
        st.divider()
        st.markdown(
            "**Usage Cap Guardrails**\n"
            f"- Max `{MAX_LIVE_CALLS_PER_SESSION}` live calls per session\n"
            f"- Max `{MAX_REVIEW_CHARS}` chars per review\n"
            "- SQLite disk cache avoids repeat billing"
        )

    tab1, tab2, tab3 = st.tabs(["Insights", "Try it live", "Experiments"])
    with tab1:
        render_insights_tab()
    with tab2:
        render_try_it_live_tab(prompt_version, model, use_live_api, api_key)
    with tab3:
        render_experiments_tab()


if __name__ == "__main__":
    main()
