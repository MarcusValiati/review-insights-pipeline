"""Command-line entry point for the pipeline.

Usage:
  python run_pipeline.py load-raw          # 1. load the Olist CSVs into BigQuery (run once)
  python run_pipeline.py enrich --n 100    # 2. enrich up to N new reviews with Gemini
  python run_pipeline.py views             # 3. (re)build the analytics view
  python run_pipeline.py questions         # 4. answer the business questions
  python run_pipeline.py run --n 100       # scheduled run: steps 2, 3 and 4
"""

import argparse

from pipeline import enrich, extract, views


def print_questions() -> None:
    for question, rows in views.business_questions():
        print(f"\n{question}")
        if not rows:
            print("  (no rows)")
            continue
        cols = list(rows[0].keys())
        print("  " + " | ".join(cols))
        for row in rows:
            print("  " + " | ".join(str(row[c]) for c in cols))


def main() -> None:
    parser = argparse.ArgumentParser(description="Review insights pipeline")
    parser.add_argument("step", choices=["load-raw", "enrich", "views", "questions", "run"])
    parser.add_argument("--n", type=int, default=100, help="max reviews to enrich in this run")
    args = parser.parse_args()

    if args.step == "load-raw":
        print("Loading raw files into BigQuery...")
        extract.load_raw()
    if args.step in ("enrich", "run"):
        print(f"Enriching up to {args.n} reviews...")
        summary = enrich.run_enrichment(args.n)
        print(f"  done: {summary}")
    if args.step in ("views", "run"):
        print("Building analytics view...")
        views.build_view()
    if args.step in ("questions", "run"):
        print_questions()


if __name__ == "__main__":
    main()
