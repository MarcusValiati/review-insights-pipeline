"""Unit tests: run without any cloud credentials (the LLM and BigQuery are not called)."""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import enrich  # noqa: E402
from pipeline.schema import InsightBatch, ReviewInsight, star_to_sentiment  # noqa: E402

REVIEWS = [
    {"review_id": "a1", "title": "", "comment": "Produto chegou quebrado"},
    {"review_id": "b2", "title": "Ótimo", "comment": "Entrega rápida, recomendo"},
]


def insight(review_id, sentiment="negative", topic="product_quality"):
    return ReviewInsight(review_id=review_id, sentiment=sentiment, topic=topic,
                         urgency="high", summary_en="Product arrived broken.")


@pytest.mark.parametrize("score,label", [(1, "negative"), (2, "negative"), (3, "neutral"),
                                         (4, "positive"), (5, "positive")])
def test_star_to_sentiment(score, label):
    assert star_to_sentiment(score) == label


def test_schema_rejects_unknown_topic():
    with pytest.raises(ValidationError):
        ReviewInsight(review_id="x", sentiment="negative", topic="weather",
                      urgency="low", summary_en="...")


def test_prompt_contains_every_review():
    payload = json.loads(enrich.build_prompt(REVIEWS).split("\n", 1)[1])
    assert [r["review_id"] for r in payload] == ["a1", "b2"]
    assert payload[0]["comment"] == "Produto chegou quebrado"


def test_validate_batch_drops_unknown_and_duplicate_ids_and_reports_missing():
    batch = InsightBatch(items=[insight("a1"), insight("a1"), insight("zz")])
    valid, missing = enrich.validate_batch(REVIEWS, batch)
    assert [v.review_id for v in valid] == ["a1"]
    assert missing == ["b2"]


def test_pending_sql_skips_already_enriched_only_when_table_exists():
    assert "NOT IN" in enrich.pending_reviews_sql(10, enriched_exists=True)
    assert "NOT IN" not in enrich.pending_reviews_sql(10, enriched_exists=False)
    assert "LIMIT 10" in enrich.pending_reviews_sql(10, enriched_exists=False)


def test_retries_on_rate_limit(monkeypatch):
    from google.genai import errors
    monkeypatch.setattr(enrich.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky_llm(reviews):
        calls["n"] += 1
        if calls["n"] < 3:
            raise errors.APIError(429, {"error": {"message": "rate limited", "status": "RESOURCE_EXHAUSTED"}})
        return InsightBatch(items=[insight("a1")]), {"input_tokens": 1, "output_tokens": 1}

    batch, _ = enrich.call_with_retries(flaky_llm, REVIEWS)
    assert calls["n"] == 3 and batch.items[0].review_id == "a1"


def test_does_not_retry_on_client_error(monkeypatch):
    from google.genai import errors
    monkeypatch.setattr(enrich.time, "sleep", lambda s: None)

    def bad_llm(reviews):
        raise errors.APIError(400, {"error": {"message": "bad request", "status": "INVALID_ARGUMENT"}})

    with pytest.raises(errors.APIError):
        enrich.call_with_retries(bad_llm, REVIEWS)
