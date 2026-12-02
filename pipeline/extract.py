"""Extract + Load (the "EL" of ELT): raw CSV files go into BigQuery as they are."""

from . import bq, config


def load_raw() -> dict[str, int]:
    """Loads the Olist CSV files into raw_* tables. Safe to re-run (tables are replaced)."""
    bq.ensure_dataset()
    counts = {}
    for table, filename in config.RAW_FILES.items():
        path = config.DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Download the Olist dataset into data/ (see README).")
        counts[table] = bq.load_csv(path, table)
        print(f"  {table}: {counts[table]:,} rows")
    return counts
