"""Central settings, read from environment variables (.env)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# BigQuery
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "")
DATASET = os.getenv("BQ_DATASET", "review_insights")
LOCATION = os.getenv("BQ_LOCATION", "US")

# Raw files (downloaded from Kaggle into data/)
DATA_DIR = ROOT / "data"
RAW_FILES = {
    "raw_reviews": "olist_order_reviews_dataset.csv",
    "raw_orders": "olist_orders_dataset.csv",
    "raw_customers": "olist_customers_dataset.csv",
}

# Table names
ENRICHED_TABLE = "enriched_reviews"
RUNS_TABLE = "pipeline_runs"
INSIGHTS_VIEW = "review_insights"

# LLM
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
REVIEWS_PER_REQUEST = int(os.getenv("REVIEWS_PER_REQUEST", "20"))  # reviews sent in one LLM call
REQUEST_PAUSE_S = float(os.getenv("REQUEST_PAUSE_S", "5"))  # pause between calls (free-tier rate limit)
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "4"))


def table_id(name: str) -> str:
    """Fully qualified table id: project.dataset.table"""
    return f"{PROJECT_ID}.{DATASET}.{name}"
