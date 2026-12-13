"""Pydantic schemas for customer review tagging and copilot outputs."""

from typing import Literal, Optional
from pydantic import BaseModel, Field

IssueType = Literal[
    "product_quality",
    "delivery",
    "packaging",
    "pricing",
    "customer_service",
    "skin_reaction_or_safety",
    "other",
    "none",
]

SentimentType = Literal["positive", "neutral", "negative"]

UrgencyType = Literal["low", "medium", "high"]


class ReviewTag(BaseModel):
    """Structured tag output for a single customer review."""

    issue_type: IssueType = Field(
        description="Primary issue category or 'none' for pure praise without issues."
    )
    sentiment: SentimentType = Field(
        description="Overall sentiment expressed by the customer."
    )
    urgency: UrgencyType = Field(
        description="Triage urgency: high for safety issues, refund demands, or legal threats."
    )
    summary: str = Field(
        min_length=3,
        max_length=240,
        description="Concise one-line summary of the customer review.",
    )


class TagCallMetrics(BaseModel):
    """Telemetry recorded for a single tagging request."""

    model: str
    prompt_version: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    cache_hit: bool = False
    attempts: int = 1
    success: bool = True
    error: Optional[str] = None


class TagResult(BaseModel):
    """Combined tag output and telemetry for a review."""

    review_id: str
    tag: Optional[ReviewTag] = None
    metrics: TagCallMetrics


class ReplyDraft(BaseModel):
    """Policy-grounded draft reply or human escalation decision."""

    status: Literal["READY", "ESCALATE_TO_HUMAN"] = Field(
        description="READY if safely answerable from policy, else ESCALATE_TO_HUMAN."
    )
    escalation_reason: Optional[str] = Field(
        default=None,
        description="Required concise reason when status is ESCALATE_TO_HUMAN.",
    )
    reply_text: str = Field(
        min_length=5,
        max_length=1200,
        description="Friendly, brief, brand-safe customer reply or ESCALATE_TO_HUMAN notice.",
    )
    cited_policy_sections: list[str] = Field(
        default_factory=list,
        description="Policy section names from faq_policy.md supporting the reply.",
    )


class ReplyRubricScore(BaseModel):
    """1-to-5 evaluation rubric for reply quality and policy compliance."""

    correctness: int = Field(ge=1, le=5)
    tone: int = Field(ge=1, le=5)
    policy_compliance: int = Field(ge=1, le=5)
    rationale: str = Field(min_length=3, max_length=400)


class ExecutiveBullet(BaseModel):
    """Single weekly executive insight paired with a concrete recommended action."""

    theme: str = Field(min_length=2, max_length=80)
    insight: str = Field(min_length=10, max_length=300)
    suggested_action: str = Field(min_length=10, max_length=300)


class WeeklyExecutiveReport(BaseModel):
    """Five-bullet weekly executive summary generated from aggregated review metrics."""

    headline: str = Field(min_length=5, max_length=160)
    bullets: list[ExecutiveBullet] = Field(min_length=5, max_length=5)

