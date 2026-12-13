"""Unit tests for Phase 2 LLM tagging pipeline (src/tagger.py)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.tagger import (
    MockTaggerCaller,
    RateLimitError,
    RawLLMResponse,
    load_prompt,
    parse_review_tag,
    render_prompt,
    tag_reviews,
)


def test_prompts_v1_v2_v3_load_and_render() -> None:
    review = "Bottle leaked in transit {unexpected braces}!"
    for version in ("v1", "v2", "v3"):
        template, prompt_hash = load_prompt(version)
        assert len(prompt_hash) == 16
        rendered = render_prompt(template, review)
        assert review in rendered


def test_parse_review_tag_strips_markdown_fences() -> None:
    raw = '```json\n{"issue_type": "packaging", "sentiment": "negative", "urgency": "medium", "summary": "Broken dropper."}\n```'
    tag = parse_review_tag(raw)
    assert tag.issue_type == "packaging"
    assert tag.urgency == "medium"


def test_retry_once_on_parse_failure_then_succeed(tmp_path: Path) -> None:
    class FlakyParseCaller:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, prompt: str, model: str) -> RawLLMResponse:
            self.calls += 1
            if self.calls == 1:
                return RawLLMResponse(text="not valid json", input_tokens=50, output_tokens=10)
            return RawLLMResponse(
                text=json.dumps(
                    {
                        "issue_type": "delivery",
                        "sentiment": "negative",
                        "urgency": "medium",
                        "summary": "Package delayed by courier.",
                    }
                ),
                input_tokens=60,
                output_tokens=20,
            )

    df = pd.DataFrame([{"review_id": "R1", "review_text_clean": "Order arrived 8 days late."}])
    caller = FlakyParseCaller()
    out_df, summary = tag_reviews(
        df,
        caller=caller,
        prompt_version="v1",
        cache_db=tmp_path / "cache.db",
        call_log_path=tmp_path / "calls.jsonl",
        failure_log_path=tmp_path / "failures.jsonl",
    )
    assert caller.calls == 2
    assert summary["succeeded"] == 1
    assert summary["failed"] == 0
    assert out_df.loc[0, "pred_issue_type"] == "delivery"
    assert summary["input_tokens"] == 110


def test_double_parse_failure_logs_failure_without_crashing(tmp_path: Path) -> None:
    class AlwaysBadCaller:
        async def generate(self, prompt: str, model: str) -> RawLLMResponse:
            return RawLLMResponse(text='{"issue_type": "invalid_label"}', input_tokens=40, output_tokens=10)

    failure_log = tmp_path / "failures.jsonl"
    df = pd.DataFrame([{"review_id": "R_BAD", "review_text_clean": "Broken cap."}])
    out_df, summary = tag_reviews(
        df,
        caller=AlwaysBadCaller(),
        prompt_version="v1",
        cache_db=tmp_path / "cache.db",
        call_log_path=tmp_path / "calls.jsonl",
        failure_log_path=failure_log,
    )
    assert summary["succeeded"] == 0
    assert summary["failed"] == 1
    assert bool(out_df.loc[0, "tag_success"]) is False
    assert failure_log.exists()
    logged = json.loads(failure_log.read_text(encoding="utf-8").strip())
    assert logged["review_id"] == "R_BAD"


def test_disk_cache_prevents_duplicate_calls(tmp_path: Path) -> None:
    class CountingCaller(MockTaggerCaller):
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, prompt: str, model: str) -> RawLLMResponse:
            self.calls += 1
            return await super().generate(prompt, model)

    df = pd.DataFrame(
        [
            {"review_id": "R1", "review_text_clean": "Leaves my skin plump and hydrated."},
            {"review_id": "R2", "review_text_clean": "Bottle leaked inside the cardboard box."},
        ]
    )
    cache_db = tmp_path / "cache.db"
    caller = CountingCaller()

    _, summary1 = tag_reviews(
        df,
        caller=caller,
        prompt_version="v2",
        cache_db=cache_db,
        call_log_path=tmp_path / "calls.jsonl",
        failure_log_path=tmp_path / "failures.jsonl",
    )
    assert caller.calls == 2
    assert summary1["cache_hits"] == 0
    assert summary1["total_cost_usd"] > 0

    _, summary2 = tag_reviews(
        df,
        caller=caller,
        prompt_version="v2",
        cache_db=cache_db,
        call_log_path=tmp_path / "calls.jsonl",
        failure_log_path=tmp_path / "failures.jsonl",
    )
    assert caller.calls == 2  # No additional LLM calls on repeat
    assert summary2["cache_hits"] == 2
    assert summary2["total_cost_usd"] == 0.0


def test_rate_limit_backoff_recovers(tmp_path: Path) -> None:
    class RateLimitedCaller(MockTaggerCaller):
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, prompt: str, model: str) -> RawLLMResponse:
            self.calls += 1
            if self.calls == 1:
                raise RateLimitError("429 Too Many Requests")
            return await super().generate(prompt, model)

    df = pd.DataFrame([{"review_id": "R1", "review_text_clean": "Great cleanser!"}])
    caller = RateLimitedCaller()
    out_df, summary = tag_reviews(
        df,
        caller=caller,
        prompt_version="v1",
        cache_db=tmp_path / "cache.db",
        call_log_path=tmp_path / "calls.jsonl",
        failure_log_path=tmp_path / "failures.jsonl",
        backoff_base_delay=0.01,
    )
    assert caller.calls == 2
    assert summary["succeeded"] == 1
    assert out_df.loc[0, "pred_issue_type"] == "none"

