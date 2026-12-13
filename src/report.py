"""Phase 5: Weekly customer voice executive summary & notification pipeline.

Aggregates review tags over the latest 7-day window (vs prior 7 days), sends
metrics + 10-15 sample summaries to Gemini for a 5-bullet executive summary
with suggested actions, saves a Markdown report, and optionally delivers via
Slack webhook or SMTP email.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import smtplib
import urllib.request
from datetime import timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from dotenv import load_dotenv

from src.schema import ExecutiveBullet, WeeklyExecutiveReport
from src.tagger import DEFAULT_MODEL, GeminiCaller, MockTaggerCaller, tag_reviews

logger = logging.getLogger(__name__)

DEFAULT_CLEAN_CSV = Path("data/processed/reviews_clean.csv")
DEFAULT_TAGGED_CSV = Path("data/processed/tagged_weekly.csv")
DEFAULT_REPORT_MD = Path("docs/weekly_report_latest.md")
DEFAULT_METRICS_JSON = Path("data/processed/weekly_metrics_latest.json")


class SummaryCaller(Protocol):
    """Protocol for generating structured WeeklyExecutiveReport."""

    def generate_report(self, prompt: str, model: str) -> WeeklyExecutiveReport:
        ...


class GeminiSummaryCaller:
    """Sync Google GenAI caller returning a validated WeeklyExecutiveReport."""

    def __init__(self, api_key: str | None = None, temperature: float = 0.2) -> None:
        from google import genai

        resolved = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env or pass --mock for offline runs."
            )
        self.client = genai.Client(api_key=resolved)
        self.temperature = temperature

    def generate_report(self, prompt: str, model: str) -> WeeklyExecutiveReport:
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=WeeklyExecutiveReport,
        )
        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        return WeeklyExecutiveReport.model_validate_json(response.text or "{}")


class MockSummaryCaller:
    """Deterministic offline executive summary generator for testing without an API key."""

    def generate_report(self, prompt: str, model: str) -> WeeklyExecutiveReport:
        metrics_json = prompt.split("<METRICS>")[1].split("</METRICS>")[0].strip()
        m = json.loads(metrics_json)
        top_issues = m.get("top_issue_types", [])
        top_name = top_issues[0]["issue_type"] if top_issues else "none"
        top_count = top_issues[0]["count"] if top_issues else 0
        second_name = top_issues[1]["issue_type"] if len(top_issues) > 1 else "delivery"
        second_count = top_issues[1]["count"] if len(top_issues) > 1 else 0
        neg_delta = m["sentiment_trend"]["negative_share_delta_pp"]
        high_urg = m["high_urgency"]["current_count"]

        return WeeklyExecutiveReport(
            headline=(
                f"Weekly Voice Digest ({m['window']['start']} to {m['window']['end']}): "
                f"{m['total_reviews']['current']} reviews, {high_urg} high-urgency escalations"
            ),
            bullets=[
                ExecutiveBullet(
                    theme="Top Complaint Drivers",
                    insight=(
                        f"'{top_name}' ({top_count} reviews) and '{second_name}' ({second_count} reviews) "
                        "led customer complaints this week."
                    ),
                    suggested_action=(
                        f"Audit fulfillment/QC logs for '{top_name}' and '{second_name}' across top affected SKUs."
                    ),
                ),
                ExecutiveBullet(
                    theme="Sentiment Trajectory",
                    insight=(
                        f"Negative review share shifted by {neg_delta:+.1f} percentage points "
                        f"versus the prior 7 days ({m['sentiment']['negative_pct']:.1f}% negative overall)."
                    ),
                    suggested_action=(
                        "Prioritise proactive follow-up on 1-2 star orders in the hardest-hit category."
                    ),
                ),
                ExecutiveBullet(
                    theme="Safety & Urgent Triage",
                    insight=(
                        f"{high_urg} high-urgency items (skin reactions, immediate refund demands, or legal threats) "
                        "require immediate human escalation."
                    ),
                    suggested_action=(
                        "Route all high-urgency tickets to the senior specialist SLA queue (<2h response)."
                    ),
                ),
                ExecutiveBullet(
                    theme="Packaging & Transit Protection",
                    insight="Leaking pumps, broken droppers, and courier delays remain recurring friction points.",
                    suggested_action="Review neck-seal torque specs and add tamper-evident cushioning on glass bottles.",
                ),
                ExecutiveBullet(
                    theme="Customer Praise & Retention",
                    insight=(
                        f"Positive feedback remains at {m['sentiment']['positive_pct']:.1f}% "
                        "with strong affinity for lightweight texture and hydration."
                    ),
                    suggested_action="Highlight top-rated routine pairings in post-purchase onboarding emails.",
                ),
            ],
        )


def _resolve_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"None of expected columns found: {candidates}")


def aggregate_weekly_metrics(
    df: pd.DataFrame,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Aggregate 7-day metrics vs prior 7 days and extract 10-15 sample summaries."""
    if df.empty:
        raise ValueError("Cannot aggregate an empty DataFrame.")

    work = df.copy()
    work["date_dt"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date_dt"]).copy()
    if work.empty:
        raise ValueError("No valid dates found in input DataFrame.")

    end_dt = pd.to_datetime(as_of_date) if as_of_date else work["date_dt"].max()
    cur_start = end_dt - timedelta(days=6)
    prev_end = cur_start - timedelta(days=1)
    prev_start = prev_end - timedelta(days=6)

    issue_col = _resolve_col(work, ["pred_issue_type", "issue_type"])
    sent_col = _resolve_col(work, ["pred_sentiment", "sentiment"])
    urg_col = _resolve_col(work, ["pred_urgency", "urgency"])
    summary_col = (
        "pred_summary"
        if "pred_summary" in work.columns
        else ("review_text_clean" if "review_text_clean" in work.columns else "review_text")
    )

    cur = work[(work["date_dt"] >= cur_start) & (work["date_dt"] <= end_dt)].copy()
    prev = work[(work["date_dt"] >= prev_start) & (work["date_dt"] <= prev_end)].copy()

    cur_n = len(cur)
    prev_n = len(prev)
    vol_delta_pct = round(((cur_n - prev_n) / prev_n) * 100, 1) if prev_n else 0.0

    # Top issue types (complaints separated from 'none', plus overall counts)
    issue_counts = cur[cur[issue_col] != "none"][issue_col].value_counts()
    top_issues = [
        {
            "issue_type": str(k),
            "count": int(v),
            "pct_of_week": round((int(v) / cur_n) * 100, 1) if cur_n else 0.0,
        }
        for k, v in issue_counts.items()
    ]

    def _sent_shares(frame: pd.DataFrame) -> dict[str, float]:
        n = len(frame)
        if n == 0:
            return {"positive_pct": 0.0, "neutral_pct": 0.0, "negative_pct": 0.0}
        vc = frame[sent_col].value_counts()
        return {
            "positive_pct": round(int(vc.get("positive", 0)) / n * 100, 1),
            "neutral_pct": round(int(vc.get("neutral", 0)) / n * 100, 1),
            "negative_pct": round(int(vc.get("negative", 0)) / n * 100, 1),
        }

    cur_sent = _sent_shares(cur)
    prev_sent = _sent_shares(prev)
    sent_trend = {
        "positive_share_delta_pp": round(cur_sent["positive_pct"] - prev_sent["positive_pct"], 1),
        "neutral_share_delta_pp": round(cur_sent["neutral_pct"] - prev_sent["neutral_pct"], 1),
        "negative_share_delta_pp": round(cur_sent["negative_pct"] - prev_sent["negative_pct"], 1),
    }

    cur_high = int((cur[urg_col] == "high").sum())
    prev_high = int((prev[urg_col] == "high").sum())
    high_by_issue = (
        cur[cur[urg_col] == "high"][issue_col].value_counts().to_dict() if cur_high else {}
    )

    # Sample 10-15 representative summaries (prioritise high urgency first, then other issues)
    urgency_rank = {"high": 0, "medium": 1, "low": 2}
    cur["_urg_rank"] = cur[urg_col].map(lambda u: urgency_rank.get(str(u), 3))
    sampled = cur.sort_values(["_urg_rank", "date_dt"], ascending=[True, False]).head(12)
    sample_summaries = [
        {
            "review_id": str(r.get("review_id", "")),
            "issue_type": str(r[issue_col]),
            "sentiment": str(r[sent_col]),
            "urgency": str(r[urg_col]),
            "summary": str(r[summary_col])[:160],
        }
        for _, r in sampled.iterrows()
    ]

    return {
        "window": {
            "start": cur_start.strftime("%Y-%m-%d"),
            "end": end_dt.strftime("%Y-%m-%d"),
            "prior_start": prev_start.strftime("%Y-%m-%d"),
            "prior_end": prev_end.strftime("%Y-%m-%d"),
        },
        "total_reviews": {
            "current": cur_n,
            "prior": prev_n,
            "delta_pct": vol_delta_pct,
        },
        "top_issue_types": top_issues,
        "sentiment": cur_sent,
        "prior_sentiment": prev_sent,
        "sentiment_trend": sent_trend,
        "high_urgency": {
            "current_count": cur_high,
            "prior_count": prev_high,
            "delta": cur_high - prev_high,
            "by_issue_type": {str(k): int(v) for k, v in high_by_issue.items()},
        },
        "sample_summaries": sample_summaries,
    }


def build_report_prompt(metrics: dict[str, Any]) -> str:
    """Construct the LLM prompt asking for a 5-bullet executive summary with actions."""
    metrics_for_prompt = {k: v for k, v in metrics.items() if k != "sample_summaries"}
    samples_text = "\n".join(
        f"- [{s['review_id']} | {s['issue_type']} | {s['sentiment']} | urgency={s['urgency']}] {s['summary']}"
        for s in metrics["sample_summaries"]
    )
    return f"""You are the Head of Customer Experience at AuraDew Botanics.
Analyze this week's customer voice metrics and sample review summaries.
Write a crisp 5-bullet executive report where EVERY bullet includes a concrete, realistic suggested action.

<METRICS>
{json.dumps(metrics_for_prompt, indent=2)}
</METRICS>

<SAMPLE_SUMMARIES>
{samples_text}
</SAMPLE_SUMMARIES>

Return valid JSON matching WeeklyExecutiveReport (1 headline + exactly 5 bullets).
"""


def format_report_markdown(
    metrics: dict[str, Any],
    summary: WeeklyExecutiveReport,
    is_mock: bool = False,
) -> str:
    """Format aggregated metrics and 5-bullet executive summary as Markdown."""
    w = metrics["window"]
    tot = metrics["total_reviews"]
    sent = metrics["sentiment"]
    trend = metrics["sentiment_trend"]
    high = metrics["high_urgency"]

    lines = [
        f"# {summary.headline}",
        "",
        (
            "> **Offline Dry-Run (`--mock`)** — generated with `MockSummaryCaller`; run with `GEMINI_API_KEY` for live Gemini synthesis.\n"
            if is_mock
            else ""
        ).rstrip(),
        f"**Period:** `{w['start']}` to `{w['end']}` (compared vs `{w['prior_start']}` to `{w['prior_end']}`)",
        "",
        "## Weekly Snapshot",
        f"- **Total Reviews:** {tot['current']} ({tot['delta_pct']:+.1f}% vs prior week's {tot['prior']})",
        f"- **Sentiment Mix:** {sent['positive_pct']:.1f}% positive ({trend['positive_share_delta_pp']:+.1f} pp) | "
        f"{sent['neutral_pct']:.1f}% neutral | {sent['negative_pct']:.1f}% negative ({trend['negative_share_delta_pp']:+.1f} pp)",
        f"- **High-Urgency Escalations:** {high['current_count']} ({high['delta']:+d} vs prior week's {high['prior_count']})",
        "",
        "## Top Issue Types",
    ]
    for item in metrics["top_issue_types"][:6]:
        lines.append(
            f"- `{item['issue_type']}`: {item['count']} ({item['pct_of_week']:.1f}%)"
        )

    lines.extend(["", "## 5-Bullet Executive Summary & Suggested Actions"])
    for idx, b in enumerate(summary.bullets, start=1):
        lines.append(
            f"{idx}. **{b.theme}:** {b.insight} **Suggested action:** {b.suggested_action}"
        )

    return "\n".join(lines) + "\n"


def send_slack_webhook(webhook_url: str, markdown_text: str) -> int:
    """Post the weekly report to a Slack incoming webhook."""
    payload = json.dumps({"text": markdown_text}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return int(resp.status)


def send_email_smtp(
    subject: str,
    body_text: str,
    smtp_host: str,
    smtp_port: int,
    smtp_user: str,
    smtp_password: str,
    recipient: str,
) -> None:
    """Send the weekly report by email using smtplib STARTTLS."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = recipient
    msg.set_content(body_text)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.send_message(msg)


def run_weekly_report(
    input_csv: Path = DEFAULT_CLEAN_CSV,
    as_of_date: str | None = None,
    model: str = DEFAULT_MODEL,
    mock: bool = False,
    auto_tag_recent: bool = True,
    report_md_path: Path = DEFAULT_REPORT_MD,
    metrics_json_path: Path = DEFAULT_METRICS_JSON,
    send_slack: bool = False,
    send_email: bool = False,
) -> dict[str, Any]:
    """Run weekly aggregation, LLM executive summary generation, and optional delivery."""
    df = pd.read_csv(input_csv)
    has_tags = any(c in df.columns for c in ("pred_issue_type", "issue_type"))

    if not has_tags:
        if not auto_tag_recent:
            raise ValueError(
                f"{input_csv} does not contain tag columns and --no-auto-tag was specified."
            )
        # Tag only the latest 14 days so current + prior 7-day comparisons stay fast & cheap.
        df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
        end_dt = pd.to_datetime(as_of_date) if as_of_date else df["date_dt"].max()
        cutoff = end_dt - timedelta(days=13)
        recent_df = df[(df["date_dt"] >= cutoff) & (df["date_dt"] <= end_dt)].drop(
            columns=["date_dt"]
        )
        tag_caller = MockTaggerCaller() if mock else GeminiCaller()
        cache_db = (
            Path("data/cache/mock_tagger_cache.db")
            if mock
            else Path("data/cache/tagger_cache.db")
        )
        df, _ = tag_reviews(
            recent_df,
            caller=tag_caller,
            prompt_version="v3",
            model=model,
            text_col="review_text_clean" if "review_text_clean" in recent_df.columns else "review_text",
            cache_db=cache_db,
        )

    metrics = aggregate_weekly_metrics(df, as_of_date=as_of_date)
    prompt = build_report_prompt(metrics)
    summary_caller: SummaryCaller = MockSummaryCaller() if mock else GeminiSummaryCaller()
    exec_report = summary_caller.generate_report(prompt, model)
    markdown = format_report_markdown(metrics, exec_report, is_mock=mock)

    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(markdown, encoding="utf-8")

    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_json_path.write_text(
        json.dumps(
            {
                "metrics": metrics,
                "executive_report": exec_report.model_dump(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    delivery: dict[str, str] = {}
    if send_slack:
        webhook = os.getenv("SLACK_WEBHOOK_URL", "").strip()
        if webhook:
            status = send_slack_webhook(webhook, markdown)
            delivery["slack"] = f"sent (HTTP {status})"
        else:
            delivery["slack"] = "skipped (SLACK_WEBHOOK_URL not set)"

    if send_email:
        host = os.getenv("SMTP_HOST", "").strip()
        port = int(os.getenv("SMTP_PORT", "587") or 587)
        user = os.getenv("SMTP_USER", "").strip()
        pwd = os.getenv("SMTP_PASSWORD", "").strip()
        recipient = os.getenv("REPORT_RECIPIENT_EMAIL", "").strip()
        if host and user and pwd and recipient:
            send_email_smtp(exec_report.headline, markdown, host, port, user, pwd, recipient)
            delivery["email"] = f"sent to {recipient}"
        else:
            delivery["email"] = "skipped (SMTP_* env vars incomplete)"

    return {
        "window": metrics["window"],
        "total_reviews": metrics["total_reviews"],
        "high_urgency": metrics["high_urgency"]["current_count"],
        "report_md": str(report_md_path),
        "metrics_json": str(metrics_json_path),
        "delivery": delivery,
    }


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Generate and deliver weekly customer voice report.")
    parser.add_argument("--input", type=Path, default=DEFAULT_CLEAN_CSV)
    parser.add_argument("--as-of", type=str, default=None, help="End date YYYY-MM-DD for 7-day window.")
    parser.add_argument("--model", type=str, default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--mock", action="store_true", help="Use offline mock callers.")
    parser.add_argument("--no-auto-tag", action="store_true")
    parser.add_argument("--send-slack", action="store_true")
    parser.add_argument("--send-email", action="store_true")
    parser.add_argument("--report-md", type=Path, default=None)
    parser.add_argument("--metrics-json", type=Path, default=None)
    args = parser.parse_args()

    default_md = Path("docs/weekly_report_mock.md") if args.mock else DEFAULT_REPORT_MD
    default_json = (
        Path("data/processed/weekly_metrics_mock.json") if args.mock else DEFAULT_METRICS_JSON
    )
    result = run_weekly_report(
        input_csv=args.input,
        as_of_date=args.as_of,
        model=args.model,
        mock=args.mock,
        auto_tag_recent=not args.no_auto_tag,
        report_md_path=args.report_md or default_md,
        metrics_json_path=args.metrics_json or default_json,
        send_slack=args.send_slack,
        send_email=args.send_email,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
