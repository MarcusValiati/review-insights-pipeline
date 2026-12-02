"""Transform (the "T" of ELT): Gemini turns free-text reviews into structured fields.

Design choices:
- Incremental: only reviews not yet enriched are processed, so re-running never duplicates work.
- Batching: several reviews per LLM call, which cuts requests (cost and rate limits).
- Structured output: the model must answer with a JSON schema (pydantic), and every item is validated.
- Resilience: retries with exponential backoff on rate-limit/availability errors.
- Observability: each run logs counts, tokens and duration to the pipeline_runs table.
"""

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Callable

from google import genai
from google.genai import errors, types

from . import bq, config
from .schema import InsightBatch, ReviewInsight

SYSTEM_INSTRUCTION = """You analyze customer reviews from a Brazilian e-commerce marketplace.
Reviews are written in Portuguese. For EACH review in the input, return one item with:
- review_id: copied exactly from the input
- sentiment: positive, neutral or negative
- topic: the main subject of the review:
    delivery (late, not delivered, shipping), product_quality (broken, defective, poor quality),
    wrong_product (different from the ad, wrong item, missing parts), customer_service (seller or
    store support), price (price, value for money), praise (positive feedback with no specific
    issue), other
- urgency: high if the customer did not receive the product, received a broken or wrong item,
  or asks for a refund or help; medium for other complaints; low for praise or neutral comments
- summary_en: one short sentence in English
Return exactly one item per input review and nothing else."""

RETRYABLE_CODES = {429, 500, 503}


# ---------------------------------------------------------------- selecting work
def pending_reviews_sql(limit: int, enriched_exists: bool) -> str:
    """Reviews with a written comment that were not enriched yet.

    FARM_FINGERPRINT gives a deterministic pseudo-random order, so each run samples
    reviews from the whole period instead of only the oldest ones.
    """
    already_done = (
        f"AND review_id NOT IN (SELECT review_id FROM `{config.table_id(config.ENRICHED_TABLE)}`)"
        if enriched_exists else ""
    )
    return f"""
        SELECT
          review_id,
          ANY_VALUE(review_comment_title) AS title,
          ANY_VALUE(review_comment_message) AS comment
        FROM `{config.table_id('raw_reviews')}`
        WHERE review_comment_message IS NOT NULL
          AND LENGTH(TRIM(review_comment_message)) > 0
          {already_done}
        GROUP BY review_id
        ORDER BY FARM_FINGERPRINT(review_id)
        LIMIT {int(limit)}
    """


# ---------------------------------------------------------------- calling the LLM
def build_prompt(reviews: list[dict]) -> str:
    payload = [
        {"review_id": r["review_id"], "title": r.get("title") or "", "comment": r["comment"]}
        for r in reviews
    ]
    return "Analyze these reviews:\n" + json.dumps(payload, ensure_ascii=False, indent=1)


def gemini_llm(reviews: list[dict]) -> tuple[InsightBatch, dict]:
    """Calls Gemini once for a batch of reviews. Returns the parsed batch and token usage."""
    client = _genai_client()
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=build_prompt(reviews),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=InsightBatch,
            temperature=0,
        ),
    )
    batch = response.parsed if isinstance(response.parsed, InsightBatch) \
        else InsightBatch.model_validate_json(response.text)
    usage = response.usage_metadata
    return batch, {
        "input_tokens": (usage.prompt_token_count or 0) if usage else 0,
        "output_tokens": (usage.candidates_token_count or 0) if usage else 0,
    }


_client_cache: list = []


def _genai_client() -> genai.Client:
    if not _client_cache:  # keep a reference: a temporary client gets closed before the request
        _client_cache.append(genai.Client())
    return _client_cache[0]


def call_with_retries(llm: Callable, reviews: list[dict]) -> tuple[InsightBatch, dict]:
    for attempt in range(config.MAX_RETRIES + 1):
        try:
            return llm(reviews)
        except errors.APIError as e:
            if e.code not in RETRYABLE_CODES or attempt == config.MAX_RETRIES:
                raise
            wait = 2 ** attempt * 5
            print(f"    API error {e.code}, retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------- validation
def validate_batch(reviews: list[dict], batch: InsightBatch) -> tuple[list[ReviewInsight], list[str]]:
    """Keeps only items whose review_id was in the request (once each). Returns (valid, missing_ids)."""
    requested = {r["review_id"] for r in reviews}
    valid, seen = [], set()
    for item in batch.items:
        if item.review_id in requested and item.review_id not in seen:
            valid.append(item)
            seen.add(item.review_id)
    missing = sorted(requested - seen)
    return valid, missing


# ---------------------------------------------------------------- the step
def run_enrichment(n_reviews: int, llm: Callable = gemini_llm) -> dict:
    """Enriches up to n_reviews pending reviews and appends them to enriched_reviews."""
    run_id = uuid.uuid4().hex[:12]
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    pending = bq.query(pending_reviews_sql(n_reviews, bq.table_exists(config.ENRICHED_TABLE)))
    print(f"  {len(pending)} pending reviews selected (run {run_id})")

    stats = {"llm_requests": 0, "input_tokens": 0, "output_tokens": 0, "failed": 0, "enriched": 0}
    size = config.REVIEWS_PER_REQUEST
    for i in range(0, len(pending), size):
        chunk = pending[i:i + size]
        if i:
            time.sleep(config.REQUEST_PAUSE_S)
        try:
            batch, usage = call_with_retries(llm, chunk)
        except Exception as e:  # one bad batch must not stop the whole run
            print(f"    batch {i // size + 1} failed: {str(e)[:120]}")
            stats["failed"] += len(chunk)
            continue
        stats["llm_requests"] += 1
        stats["input_tokens"] += usage["input_tokens"]
        stats["output_tokens"] += usage["output_tokens"]

        valid, missing = validate_batch(chunk, batch)
        stats["failed"] += len(missing)
        now = datetime.now(timezone.utc).isoformat()
        rows = [{**item.model_dump(mode="json"), "model": config.GEMINI_MODEL,
                 "run_id": run_id, "processed_at": now} for item in valid]
        bq.append_rows(config.ENRICHED_TABLE, rows, bq.ENRICHED_SCHEMA)  # saved per batch: a crash loses little
        stats["enriched"] += len(rows)
        print(f"    batch {i // size + 1}: {len(rows)} enriched, {len(missing)} missing")

    duration = round(time.perf_counter() - t0, 1)
    bq.append_rows(config.RUNS_TABLE, [{
        "run_id": run_id, "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(), "model": config.GEMINI_MODEL,
        "reviews_requested": len(pending), "reviews_enriched": stats["enriched"],
        "reviews_failed": stats["failed"], "llm_requests": stats["llm_requests"],
        "input_tokens": stats["input_tokens"], "output_tokens": stats["output_tokens"],
        "duration_s": duration,
    }], bq.RUNS_SCHEMA)
    return {"run_id": run_id, "selected": len(pending), **stats, "duration_s": duration}
