"""Evaluates the LLM enrichment.

1. Sentiment vs. the customer's own star rating (1-2 negative, 3 neutral, 4-5 positive),
   compared with a classic baseline: TF-IDF + logistic regression trained on the reviews
   that were NOT enriched, and tested on the same reviews the LLM labeled.
2. Topic accuracy against a small hand-labeled sample (topics have no automatic label):
     python evaluation/evaluate.py --export-sample 50   # writes evaluation/topic_sample.csv
     (fill the human_topic column by hand)
     python evaluation/evaluate.py --score-sample       # topic accuracy

Usage:  python evaluation/evaluate.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import bq, config  # noqa: E402
from pipeline.schema import Topic, star_to_sentiment  # noqa: E402

LABELS = ["negative", "neutral", "positive"]
OUT_DIR = ROOT / "evaluation"
SAMPLE_PATH = OUT_DIR / "topic_sample.csv"


# ---------------------------------------------------------------- data
def fetch_rows() -> tuple[list[dict], list[dict]]:
    """Returns (evaluated rows: enriched reviews with LLM output, training rows: the rest)."""
    v = config.table_id(config.INSIGHTS_VIEW)
    raw = config.table_id("raw_reviews")
    evaluated = bq.query(f"SELECT review_id, comment, review_score, sentiment, topic FROM `{v}`")
    training = bq.query(f"""
        SELECT review_id, ANY_VALUE(review_comment_message) AS comment, ANY_VALUE(review_score) AS review_score
        FROM `{raw}`
        WHERE review_comment_message IS NOT NULL AND LENGTH(TRIM(review_comment_message)) > 0
          AND review_id NOT IN (SELECT review_id FROM `{v}`)
        GROUP BY review_id""")
    return evaluated, training


# ---------------------------------------------------------------- metrics
def metrics(y_true: list[str], y_pred: list[str]) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), 3),
        "confusion_matrix": {"labels": LABELS,
                             "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
    }


def compare(evaluated: list[dict], training: list[dict]) -> dict:
    """LLM vs. TF-IDF baseline on the same reviews, both scored against the star rating."""
    y_true = [star_to_sentiment(int(r["review_score"])) for r in evaluated]

    baseline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    baseline.fit([r["comment"] for r in training],
                 [star_to_sentiment(int(r["review_score"])) for r in training])
    baseline_pred = list(baseline.predict([r["comment"] for r in evaluated]))

    topics = {}
    for r in evaluated:
        topics[r["topic"]] = topics.get(r["topic"], 0) + 1

    return {
        "n_evaluated": len(evaluated),
        "n_baseline_training": len(training),
        "llm": metrics(y_true, [r["sentiment"] for r in evaluated]),
        "tfidf_baseline": metrics(y_true, baseline_pred),
        "topic_distribution": dict(sorted(topics.items(), key=lambda kv: -kv[1])),
    }


# ---------------------------------------------------------------- topic sample (human labels)
def export_sample(evaluated: list[dict], n: int) -> None:
    rows = sorted(evaluated, key=lambda r: r["review_id"])[:n]
    with open(SAMPLE_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "comment", "llm_topic", "human_topic"])
        for r in rows:
            w.writerow([r["review_id"], r["comment"], r["topic"], ""])
    print(f"Wrote {len(rows)} reviews to {SAMPLE_PATH}.")
    print("Fill human_topic with one of: " + ", ".join(t.value for t in Topic))


def score_sample() -> dict:
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["human_topic"].strip()]
    hits = sum(r["llm_topic"] == r["human_topic"].strip() for r in rows)
    result = {"n_labeled": len(rows), "topic_accuracy": round(hits / len(rows), 3) if rows else None}
    print(json.dumps(result, indent=2))
    return result


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-sample", type=int, metavar="N")
    parser.add_argument("--score-sample", action="store_true")
    args = parser.parse_args()

    if args.score_sample:
        result = score_sample()
        (OUT_DIR / "topic_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return

    evaluated, training = fetch_rows()
    if args.export_sample:
        export_sample(evaluated, args.export_sample)
        return

    result = compare(evaluated, training)
    print(f"Evaluated reviews: {result['n_evaluated']} (baseline trained on {result['n_baseline_training']})\n")
    print("| Model | Accuracy | Macro-F1 |\n|---|---|---|")
    for name in ("llm", "tfidf_baseline"):
        print(f"| {name} | {result[name]['accuracy']} | {result[name]['macro_f1']} |")
    print("\nConfusion matrix (rows = star label, cols = LLM):", LABELS)
    for label, row in zip(LABELS, result["llm"]["confusion_matrix"]["rows_true_cols_pred"]):
        print(f"  {label:<9} {row}")
    print("\nTopics:", result["topic_distribution"])
    (OUT_DIR / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nSaved to evaluation/results.json")


if __name__ == "__main__":
    main()
