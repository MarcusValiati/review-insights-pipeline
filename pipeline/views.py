"""Builds the analytics view and runs the business questions in sql/business_questions.sql."""

import re

from . import bq, config

SQL_DIR = config.ROOT / "sql"


def render(sql: str) -> str:
    return sql.replace("{project}", config.PROJECT_ID).replace("{dataset}", config.DATASET)


def build_view() -> None:
    bq.client().query(render((SQL_DIR / "insights_view.sql").read_text(encoding="utf-8"))).result()
    print(f"  view {config.table_id(config.INSIGHTS_VIEW)} ready")


def business_questions() -> list[tuple[str, list[dict]]]:
    """Each query in the file starts with a '-- Q:' comment holding the question."""
    text = render((SQL_DIR / "business_questions.sql").read_text(encoding="utf-8"))
    blocks = [b.strip() for b in re.split(r"^-- Q: ", text, flags=re.MULTILINE) if b.strip()]
    results = []
    for block in blocks:
        question, sql = block.split("\n", 1)
        results.append((question.strip(), bq.query(sql)))
    return results
