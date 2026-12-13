"""Unit tests for Phase 4 policy-grounded reply drafter (src/reply_drafter.py)."""

import asyncio
from pathlib import Path
import pandas as pd

from src.reply_drafter import (
    MockReplyCaller,
    build_reply_prompt,
    draft_reply,
    enforce_escalation_guardrail,
    evaluate_replies_async,
    load_policy_doc,
)
from src.schema import ReplyDraft, ReviewTag


def test_full_policy_doc_embedded_in_prompt() -> None:
    policy = load_policy_doc()
    tag = ReviewTag(
        issue_type="packaging",
        sentiment="negative",
        urgency="medium",
        summary="Bottle leaked in transit.",
    )
    prompt = build_reply_prompt("Bottle leaked.", tag, policy)
    assert "30-Day Satisfaction Guarantee" in prompt
    assert "ESCALATE_TO_HUMAN" in prompt


def test_guardrail_forces_escalation_on_high_urgency_and_safety() -> None:
    unsafe_draft = ReplyDraft(
        status="READY",
        reply_text="Sorry to hear that, try applying less.",
    )
    safety_tag = ReviewTag(
        issue_type="skin_reaction_or_safety",
        sentiment="negative",
        urgency="high",
        summary="Burning sensation and redness.",
    )
    enforced = enforce_escalation_guardrail(unsafe_draft, safety_tag)
    assert enforced.status == "ESCALATE_TO_HUMAN"
    assert enforced.escalation_reason
    assert enforced.reply_text.startswith("ESCALATE_TO_HUMAN")


def test_out_of_policy_question_escalates() -> None:
    tag = ReviewTag(
        issue_type="other",
        sentiment="neutral",
        urgency="low",
        summary="Asking about pregnancy safety.",
    )
    draft = draft_reply(
        "Love the texture, is this serum safe to use during pregnancy?",
        tag=tag,
        caller=MockReplyCaller(),
    )
    assert draft.status == "ESCALATE_TO_HUMAN"
    assert draft.escalation_reason is not None


def test_in_policy_packaging_reply_is_grounded() -> None:
    tag = ReviewTag(
        issue_type="packaging",
        sentiment="negative",
        urgency="medium",
        summary="Dropper arrived cracked.",
    )
    draft = draft_reply(
        "The glass dropper arrived chipped in the box.",
        tag=tag,
        caller=MockReplyCaller(),
    )
    assert draft.status == "READY"
    assert "7 days" in draft.reply_text
    assert "Order ID" in draft.reply_text


def test_eval_30_end_to_end(tmp_path: Path) -> None:
    out_csv = tmp_path / "reply_eval_30.csv"
    report_md = tmp_path / "reply_eval.md"
    summary = asyncio.run(
        evaluate_replies_async(
            out_csv=out_csv,
            report_md=report_md,
            is_mock=True,
        )
    )
    assert summary["n_reviews"] == 30
    assert summary["escalations"] >= 3
    assert out_csv.exists()
    assert report_md.exists()
    df = pd.read_csv(out_csv)
    assert len(df) == 30
    assert df["judge_policy_compliance"].between(1, 5).all()

