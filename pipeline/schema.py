"""Data contracts: the structured output the LLM must return, validated with pydantic."""

from enum import Enum

from pydantic import BaseModel, Field


class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class Topic(str, Enum):
    delivery = "delivery"                  # late, not delivered, shipping problems
    product_quality = "product_quality"    # broken, defective, poor quality
    wrong_product = "wrong_product"        # different from the ad, wrong item, missing parts
    customer_service = "customer_service"  # seller/store support, no answer
    price = "price"                        # price, value for money
    praise = "praise"                      # positive feedback without a specific issue
    other = "other"


class Urgency(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class ReviewInsight(BaseModel):
    """What the LLM extracts from one review."""
    review_id: str = Field(description="The review_id exactly as given in the input.")
    sentiment: Sentiment
    topic: Topic = Field(description="The main subject of the review.")
    urgency: Urgency = Field(description="How urgently the company should act on this review.")
    summary_en: str = Field(description="One short sentence in English summarizing the review.")


class InsightBatch(BaseModel):
    """The LLM answers with one item per review in the request."""
    items: list[ReviewInsight]


def star_to_sentiment(score: int) -> str:
    """Weak label from the customer's own star rating: 1-2 negative, 3 neutral, 4-5 positive."""
    if score <= 2:
        return Sentiment.negative.value
    if score == 3:
        return Sentiment.neutral.value
    return Sentiment.positive.value
