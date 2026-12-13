"""Unit tests for Phase 5 weekly report and delivery pipeline (src/report.py)."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from src.report import (
    MockSummaryCaller,
    aggregate_weekly_metrics,
    build_report_prompt,
    format_report_markdown,
    run_weekly_report,
    send_email_smtp,
    send_slack_webhook,
)


def _sample_weekly_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Current week: 2026-12-06 .. 2026-12-12
            {
                "review_id": "C1",
                "date": "2026-12-12",
                "pred_issue_type": "skin_reaction_or_safety",
                "pred_sentiment": "negative",
                "pred_urgency": "high",
                "pred_summary": "Burning reaction after applying serum.",
            },
            {
                "review_id": "C2",
                "date": "2026-12-10",
                "pred_issue_type": "packaging",
                "pred_sentiment": "negative",
                "pred_urgency": "medium",
                "pred_summary": "Bottle leaked inside box.",
            },
            {
                "review_id": "C3",
                "date": "2026-12-08",
                "pred_issue_type": "none",
                "pred_sentiment": "positive",
                "pred_urgency": "low",
                "pred_summary": "Great lightweight hydration.",
            },
            # Prior week: 2026-11-29 .. 2026-12-05
            {
                "review_id": "P1",
                "date": "2026-12-03",
                "pred_issue_type": "none",
                "pred_sentiment": "positive",
                "pred_urgency": "low",
                "pred_summary": "Smooth finish under SPF.",
            },
            {
                "review_id": "P2",
                "date": "2026-12-01",
                "pred_issue_type": "delivery",
                "pred_sentiment": "neutral",
                "pred_urgency": "low",
                "pred_summary": "Arrived slightly late.",
            },
        ]
    )


def test_aggregate_weekly_metrics_computes_trends_and_high_urgency() -> None:
    metrics = aggregate_weekly_metrics(_sample_weekly_df())
    assert metrics["window"]["start"] == "2026-12-06"
    assert metrics["window"]["end"] == "2026-12-12"
    assert metrics["total_reviews"]["current"] == 3
    assert metrics["total_reviews"]["prior"] == 2
    assert metrics["high_urgency"]["current_count"] == 1
    assert metrics["high_urgency"]["delta"] == 1
    assert metrics["sentiment_trend"]["negative_share_delta_pp"] == 66.7
    assert len(metrics["sample_summaries"]) == 3


def test_five_bullet_executive_summary_and_markdown() -> None:
    metrics = aggregate_weekly_metrics(_sample_weekly_df())
    prompt = build_report_prompt(metrics)
    report = MockSummaryCaller().generate_report(prompt, "gemini-2.5-flash")
    assert len(report.bullets) == 5
    md = format_report_markdown(metrics, report, is_mock=True)
    assert "## 5-Bullet Executive Summary & Suggested Actions" in md
    assert md.count("**Suggested action:**") == 5


def test_slack_and_smtp_senders_mocked(monkeypatch) -> None:
    fake_resp = MagicMock()
    fake_resp.status = 200
    fake_resp.__enter__.return_value = fake_resp
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=15: fake_resp)

    status = send_slack_webhook("https://hooks.slack.com/services/test", "Hello report")
    assert status == 200

    fake_smtp = MagicMock()
    fake_smtp.__enter__.return_value = fake_smtp
    monkeypatch.setattr("smtplib.SMTP", lambda host, port, timeout=20: fake_smtp)

    send_email_smtp(
        subject="Weekly Report",
        body_text="Body",
        smtp_host="smtp.example.com",
        smtp_port=587,
        smtp_user="bot@example.com",
        smtp_password="secret",
        recipient="lead@example.com",
    )
    fake_smtp.starttls.assert_called_once()
    fake_smtp.login.assert_called_once_with("bot@example.com", "secret")
    fake_smtp.send_message.assert_called_once()


def test_run_weekly_report_end_to_end_and_n8n_json(tmp_path: Path) -> None:
    report_md = tmp_path / "weekly.md"
    metrics_json = tmp_path / "weekly.json"
    res = run_weekly_report(
        input_csv=Path("data/processed/reviews_clean.csv"),
        mock=True,
        report_md_path=report_md,
        metrics_json_path=metrics_json,
    )
    assert res["total_reviews"]["current"] > 0
    assert report_md.exists()
    assert metrics_json.exists()

    n8n = json.loads(Path("automation/n8n_weekly_report_workflow.json").read_text(encoding="utf-8"))
    assert len(n8n["nodes"]) == 4

