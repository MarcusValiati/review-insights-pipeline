"""BigQuery helpers. Everything is written with batch load jobs (no DML),
which is the right pattern for batch pipelines and also works in the BigQuery sandbox."""

from functools import lru_cache
from pathlib import Path

from google.api_core.exceptions import NotFound
from google.cloud import bigquery

from . import config


@lru_cache(maxsize=1)
def client() -> bigquery.Client:
    return bigquery.Client(project=config.PROJECT_ID or None, location=config.LOCATION)


def ensure_dataset() -> None:
    dataset = bigquery.Dataset(f"{config.PROJECT_ID}.{config.DATASET}")
    dataset.location = config.LOCATION
    client().create_dataset(dataset, exists_ok=True)


def table_exists(name: str) -> bool:
    try:
        client().get_table(config.table_id(name))
        return True
    except NotFound:
        return False


def load_csv(path: Path, table: str) -> int:
    """Loads a CSV file into a table, replacing its content (idempotent)."""
    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.CSV,
        skip_leading_rows=1,
        autodetect=True,
        allow_quoted_newlines=True,  # review comments contain line breaks
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    with open(path, "rb") as f:
        job = client().load_table_from_file(f, config.table_id(table), job_config=job_config)
    job.result()
    return client().get_table(config.table_id(table)).num_rows


def append_rows(table: str, rows: list[dict], schema: list[bigquery.SchemaField]) -> None:
    """Appends rows with a load job (batch insert, no streaming)."""
    if not rows:
        return
    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        create_disposition=bigquery.CreateDisposition.CREATE_IF_NEEDED,
    )
    client().load_table_from_json(rows, config.table_id(table), job_config=job_config).result()


def query(sql: str) -> list[dict]:
    return [dict(row) for row in client().query(sql).result()]


ENRICHED_SCHEMA = [
    bigquery.SchemaField("review_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("sentiment", "STRING"),
    bigquery.SchemaField("topic", "STRING"),
    bigquery.SchemaField("urgency", "STRING"),
    bigquery.SchemaField("summary_en", "STRING"),
    bigquery.SchemaField("model", "STRING"),
    bigquery.SchemaField("run_id", "STRING"),
    bigquery.SchemaField("processed_at", "TIMESTAMP"),
]

RUNS_SCHEMA = [
    bigquery.SchemaField("run_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("started_at", "TIMESTAMP"),
    bigquery.SchemaField("finished_at", "TIMESTAMP"),
    bigquery.SchemaField("model", "STRING"),
    bigquery.SchemaField("reviews_requested", "INTEGER"),
    bigquery.SchemaField("reviews_enriched", "INTEGER"),
    bigquery.SchemaField("reviews_failed", "INTEGER"),
    bigquery.SchemaField("llm_requests", "INTEGER"),
    bigquery.SchemaField("input_tokens", "INTEGER"),
    bigquery.SchemaField("output_tokens", "INTEGER"),
    bigquery.SchemaField("duration_s", "FLOAT"),
]
