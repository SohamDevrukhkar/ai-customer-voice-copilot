"""Phase 2: LLM tagging pipeline with Gemini, Pydantic validation, disk cache, and backoff."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from dotenv import load_dotenv
from pydantic import ValidationError

from src.schema import ReviewTag, TagCallMetrics, TagResult

logger = logging.getLogger(__name__)

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_CACHE_DB = Path("data/cache/tagger_cache.db")
DEFAULT_CALL_LOG = Path("data/cache/call_log.jsonl")
DEFAULT_FAILURE_LOG = Path("data/cache/tag_failures.jsonl")
DEFAULT_MODEL = "gemini-2.5-flash"

# Approximate USD rates per 1M tokens for cost estimation & experiment logging.
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
}

FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True)
class RawLLMResponse:
    """Raw text and token usage returned by an LLM backend."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMCaller(Protocol):
    """Protocol for async LLM callers (Gemini live or mock/test callers)."""

    async def generate(self, prompt: str, model: str) -> RawLLMResponse:
        ...


class RateLimitError(RuntimeError):
    """Raised when an upstream API rate limit or transient error occurs."""


def load_prompt(
    prompt_version: str = "v1",
    prompts_dir: Path = DEFAULT_PROMPTS_DIR,
) -> tuple[str, str]:
    """Load prompt template by version name ('v1', 'v2', 'v3') or file path."""
    candidate = Path(prompt_version)
    if candidate.is_file():
        path = candidate
    else:
        name = prompt_version if prompt_version.endswith(".txt") else f"{prompt_version}.txt"
        path = prompts_dir / name

    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    template = path.read_text(encoding="utf-8")
    prompt_hash = hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]
    return template, prompt_hash


def render_prompt(template: str, review_text: str) -> str:
    """Safely inject review text without breaking JSON braces in few-shot prompts."""
    if "{review_text}" in template:
        return template.replace("{review_text}", review_text)
    return f"{template.rstrip()}\n\nReview:\n{review_text}\n"


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate call cost in USD from token counts."""
    rates = MODEL_PRICING_PER_1M.get(model, {"input": 0.15, "output": 0.60})
    cost = (input_tokens / 1_000_000) * rates["input"] + (
        output_tokens / 1_000_000
    ) * rates["output"]
    return round(cost, 8)


def parse_review_tag(raw_text: str) -> ReviewTag:
    """Strip optional markdown fences and validate JSON against ReviewTag."""
    cleaned = FENCE_PATTERN.sub("", raw_text.strip()).strip()
    payload = json.loads(cleaned)
    return ReviewTag.model_validate(payload)


def make_cache_key(
    model: str,
    prompt_version: str,
    prompt_hash: str,
    review_text: str,
    caller_mode: str = "live",
) -> str:
    """Build a deterministic SHA-256 cache key for a tagging request."""
    raw = f"{caller_mode}|{model}|{prompt_version}|{prompt_hash}|{review_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class DiskTagCache:
    """SQLite-backed disk cache so identical tagging calls are never paid twice."""

    def __init__(self, db_path: Path = DEFAULT_CACHE_DB) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30.0)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tag_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    tag_json TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str) -> ReviewTag | None:
        """Return cached ReviewTag if present, else None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT tag_json FROM tag_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return ReviewTag.model_validate_json(row[0])

    def set(
        self,
        cache_key: str,
        model: str,
        prompt_version: str,
        tag: ReviewTag,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        """Persist a validated ReviewTag to disk."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tag_cache
                (cache_key, model, prompt_version, tag_json, input_tokens, output_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    model,
                    prompt_version,
                    tag.model_dump_json(),
                    input_tokens,
                    output_tokens,
                    now,
                ),
            )
            conn.commit()


class GeminiCaller:
    """Live async caller backed by the Google GenAI SDK."""

    def __init__(self, api_key: str | None = None, temperature: float = 0.0) -> None:
        from google import genai

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env or pass --mock for offline runs."
            )
        self.client = genai.Client(api_key=resolved_key)
        self.temperature = temperature

    async def generate(self, prompt: str, model: str) -> RawLLMResponse:
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=ReviewTag,
        )
        try:
            response = await self.client.aio.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("429", "rate", "quota", "resource_exhausted", "503", "timeout")):
                raise RateLimitError(str(exc)) from exc
            raise

        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        candidates = int(getattr(usage, "candidates_token_count", 0) or 0)
        thoughts = int(getattr(usage, "thoughts_token_count", 0) or 0)
        return RawLLMResponse(
            text=response.text or "",
            input_tokens=input_tokens,
            output_tokens=candidates + thoughts,
        )


class MockTaggerCaller:
    """Offline deterministic caller for pipeline testing without an API key."""

    async def generate(self, prompt: str, model: str) -> RawLLMResponse:
        await asyncio.sleep(0.002)
        review_section = prompt.split("Review:")[-1].split("Now classify this review:")[-1].strip()
        text = review_section.lower()

        issue_type = "none"
        sentiment = "positive"
        urgency = "low"

        if any(k in text for k in ("burning", "hives", "swelling", "cystic", "flushed bright red", "unsafe")):
            issue_type, sentiment, urgency = "skin_reaction_or_safety", "negative", "high"
        elif any(k in text for k in ("refund my full amount", "immediate refund", "legal action", "consumer forum", "dispute the charge")):
            urgency = "high"
            sentiment = "negative"
            if "shattered" in text or "glass" in text:
                issue_type = "packaging"
            elif "never arrived" in text:
                issue_type = "delivery"
            else:
                issue_type = "customer_service"
        elif "support replied" in text or "free replacement" in text:
            issue_type, sentiment, urgency = "customer_service", "positive", "low"
        elif any(k in text for k in ("bot replies", "closed my ticket", "customer care for my refund")):
            issue_type = "customer_service"
            sentiment = "negative"
            urgency = "high" if "refund" in text else "medium"
        elif any(k in text for k in ("leaked", "leak", "dropper", "pump", "tamper seal", "crushed")):
            issue_type, sentiment, urgency = "packaging", "negative", "medium"
        elif any(k in text for k in ("label created", "delivery", "shipping", "courier", "instead of the sunscreen", "bahut slow")):
            issue_type = "delivery"
            sentiment = "neutral" if "acha hai" in text else "negative"
            urgency = "medium"
        elif any(k in text for k in ("tiny for the price", "too expensive", "steep", "price jumped")):
            issue_type, sentiment, urgency = "pricing", "neutral", "low"
        elif any(k in text for k in ("oxidised", "pills badly", "watery", "zero difference", "separated")):
            issue_type, sentiment, urgency = "product_quality", "negative", "low"
        elif any(k in text for k in ("gift note", "promo sample", "nothing magical")):
            issue_type = "other"
            sentiment = "neutral" if "nothing magical" in text else "negative"
            urgency = "low"

        summary = review_section.splitlines()[0][:140].strip() or "Customer review summary."
        payload = json.dumps(
            {
                "issue_type": issue_type,
                "sentiment": sentiment,
                "urgency": urgency,
                "summary": summary,
            }
        )
        in_tok = max(40, len(prompt.split()))
        out_tok = max(20, len(payload.split()))
        return RawLLMResponse(text=payload, input_tokens=in_tok, output_tokens=out_tok)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


async def _call_with_backoff(
    caller: LLMCaller,
    prompt: str,
    model: str,
    max_retries: int = 4,
    base_delay: float = 1.0,
) -> RawLLMResponse:
    """Retry transient rate-limit errors with exponential backoff and jitter."""
    for attempt in range(max_retries + 1):
        try:
            return await caller.generate(prompt, model)
        except RateLimitError:
            if attempt >= max_retries:
                raise
            delay = base_delay * (2**attempt) + random.uniform(0.0, 0.4)
            logger.warning("Rate limited on %s; retrying in %.2fs", model, delay)
            await asyncio.sleep(delay)
    raise RuntimeError("Unreachable backoff exit")


async def tag_single_review(
    review_id: str,
    review_text: str,
    caller: LLMCaller,
    template: str,
    prompt_hash: str,
    prompt_version: str,
    model: str,
    cache: DiskTagCache | None = None,
    bypass_cache: bool = False,
    call_log_path: Path = DEFAULT_CALL_LOG,
    failure_log_path: Path = DEFAULT_FAILURE_LOG,
    backoff_base_delay: float = 1.0,
) -> TagResult:
    """Tag one review with disk caching, Pydantic validation, 1 parse retry, and logging."""
    caller_mode = "mock" if isinstance(caller, MockTaggerCaller) else "live"
    cache_key = make_cache_key(
        model, prompt_version, prompt_hash, review_text, caller_mode=caller_mode
    )

    if cache is not None and not bypass_cache:
        cached = cache.get(cache_key)
        if cached is not None:
            metrics = TagCallMetrics(
                model=model,
                prompt_version=prompt_version,
                latency_ms=0.0,
                cost_usd=0.0,
                cache_hit=True,
                attempts=0,
                success=True,
            )
            _append_jsonl(
                call_log_path,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "review_id": review_id,
                    **metrics.model_dump(),
                },
            )
            return TagResult(review_id=review_id, tag=cached, metrics=metrics)

    base_prompt = render_prompt(template, review_text)
    total_in = 0
    total_out = 0
    last_error = ""
    last_raw = ""
    t0 = time.perf_counter()

    # Validate with Pydantic; on a parse failure, retry once, then log the failure.
    for attempt in (1, 2):
        prompt_to_send = (
            base_prompt
            if attempt == 1
            else (
                f"{base_prompt}\n\nIMPORTANT: Your previous response was not valid JSON "
                f"matching the schema ({last_error}). Output ONLY a valid JSON object."
            )
        )
        try:
            resp = await _call_with_backoff(
                caller, prompt_to_send, model, base_delay=backoff_base_delay
            )
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            last_raw = resp.text
            tag = parse_review_tag(resp.text)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            cost_usd = estimate_cost_usd(model, total_in, total_out)

            if cache is not None:
                cache.set(cache_key, model, prompt_version, tag, total_in, total_out)

            metrics = TagCallMetrics(
                model=model,
                prompt_version=prompt_version,
                input_tokens=total_in,
                output_tokens=total_out,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                cache_hit=False,
                attempts=attempt,
                success=True,
            )
            _append_jsonl(
                call_log_path,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "review_id": review_id,
                    **metrics.model_dump(),
                },
            )
            return TagResult(review_id=review_id, tag=tag, metrics=metrics)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Parse failure on %s (attempt %d/2): %s", review_id, attempt, last_error
            )
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            logger.error("API error on %s: %s", review_id, last_error)
            break

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    cost_usd = estimate_cost_usd(model, total_in, total_out)
    metrics = TagCallMetrics(
        model=model,
        prompt_version=prompt_version,
        input_tokens=total_in,
        output_tokens=total_out,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        cache_hit=False,
        attempts=2,
        success=False,
        error=last_error,
    )
    _append_jsonl(
        failure_log_path,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "review_id": review_id,
            "model": model,
            "prompt_version": prompt_version,
            "error": last_error,
            "raw_response": last_raw,
        },
    )
    _append_jsonl(
        call_log_path,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "review_id": review_id,
            **metrics.model_dump(),
        },
    )
    return TagResult(review_id=review_id, tag=None, metrics=metrics)


async def tag_reviews_async(
    df: pd.DataFrame,
    caller: LLMCaller,
    prompt_version: str = "v1",
    model: str = DEFAULT_MODEL,
    text_col: str = "review_text_clean",
    id_col: str = "review_id",
    concurrency: int = 5,
    cache_db: Path | None = DEFAULT_CACHE_DB,
    bypass_cache: bool = False,
    call_log_path: Path = DEFAULT_CALL_LOG,
    failure_log_path: Path = DEFAULT_FAILURE_LOG,
    prompts_dir: Path = DEFAULT_PROMPTS_DIR,
    backoff_base_delay: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tag a DataFrame of reviews concurrently and return augmented DataFrame + summary."""
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found in input DataFrame.")

    template, prompt_hash = load_prompt(prompt_version, prompts_dir=prompts_dir)
    cache = DiskTagCache(cache_db) if cache_db is not None else None
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _bounded_tag(idx: int, row: pd.Series) -> TagResult:
        rid = str(row[id_col]) if id_col in df.columns else f"ROW-{idx}"
        rtext = str(row[text_col])
        async with semaphore:
            return await tag_single_review(
                review_id=rid,
                review_text=rtext,
                caller=caller,
                template=template,
                prompt_hash=prompt_hash,
                prompt_version=prompt_version,
                model=model,
                cache=cache,
                bypass_cache=bypass_cache,
                call_log_path=call_log_path,
                failure_log_path=failure_log_path,
                backoff_base_delay=backoff_base_delay,
            )

    tasks = [_bounded_tag(i, row) for i, (_, row) in enumerate(df.iterrows())]
    results: list[TagResult] = await asyncio.gather(*tasks)

    out_df = df.copy().reset_index(drop=True)
    out_df["pred_issue_type"] = [r.tag.issue_type if r.tag else None for r in results]
    out_df["pred_sentiment"] = [r.tag.sentiment if r.tag else None for r in results]
    out_df["pred_urgency"] = [r.tag.urgency if r.tag else None for r in results]
    out_df["pred_summary"] = [r.tag.summary if r.tag else None for r in results]
    out_df["tag_success"] = [r.metrics.success for r in results]
    out_df["cache_hit"] = [r.metrics.cache_hit for r in results]
    out_df["latency_ms"] = [r.metrics.latency_ms for r in results]
    out_df["cost_usd"] = [r.metrics.cost_usd for r in results]

    total = len(results)
    succeeded = sum(1 for r in results if r.metrics.success)
    cache_hits = sum(1 for r in results if r.metrics.cache_hit)
    non_cached_latencies = [r.metrics.latency_ms for r in results if not r.metrics.cache_hit]
    avg_latency_ms = (
        round(sum(non_cached_latencies) / len(non_cached_latencies), 2)
        if non_cached_latencies
        else 0.0
    )
    total_cost = round(sum(r.metrics.cost_usd for r in results), 6)
    total_in = sum(r.metrics.input_tokens for r in results)
    total_out = sum(r.metrics.output_tokens for r in results)

    summary = {
        "total_rows": total,
        "succeeded": succeeded,
        "failed": total - succeeded,
        "cache_hits": cache_hits,
        "model": model,
        "prompt_version": prompt_version,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "avg_latency_ms": avg_latency_ms,
        "total_cost_usd": total_cost,
        "cost_per_1k_usd": round((total_cost / total) * 1000, 4) if total else 0.0,
    }
    return out_df, summary


def tag_reviews(
    df: pd.DataFrame,
    caller: LLMCaller,
    **kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Synchronous convenience wrapper around tag_reviews_async."""
    return asyncio.run(tag_reviews_async(df, caller=caller, **kwargs))


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Tag customer reviews with Gemini LLM.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/labeled_sample.csv"),
        help="Input CSV path (must have review_text_clean or review_text).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/tagged_sample.csv"),
        help="Output CSV path for tagged predictions.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="v1",
        help="Prompt version name (v1, v2, v3) or file path.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        help="Gemini model identifier.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of rows to tag (e.g. 50).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Max concurrent async LLM requests.",
    )
    parser.add_argument(
        "--bypass-cache",
        action="store_true",
        help="Ignore existing disk cache entries.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use offline deterministic mock caller instead of live Gemini API.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.limit is not None:
        df = df.head(args.limit).copy()

    text_col = "review_text_clean" if "review_text_clean" in df.columns else "review_text"
    caller: LLMCaller = MockTaggerCaller() if args.mock else GeminiCaller()
    cache_db = Path("data/cache/mock_tagger_cache.db") if args.mock else DEFAULT_CACHE_DB

    tagged_df, summary = tag_reviews(
        df,
        caller=caller,
        prompt_version=args.prompt,
        model=args.model,
        text_col=text_col,
        concurrency=args.concurrency,
        cache_db=cache_db,
        bypass_cache=args.bypass_cache,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tagged_df.to_csv(args.output, index=False)
    print(json.dumps(summary, indent=2))
    print(f"Saved tagged output -> {args.output}")


if __name__ == "__main__":
    main()
