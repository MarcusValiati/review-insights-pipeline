# Review Insights Pipeline — LLM-powered ELT on BigQuery with Gemini

A batch data pipeline that turns thousands of free-text customer reviews into structured,
queryable insights. Raw data is loaded into **BigQuery**, **Gemini** classifies each review
(sentiment, topic, urgency and an English summary) using **structured outputs**, and an
analytics layer answers business questions such as *"what do customers complain about most,
and where?"*.

Data: the public [Brazilian E-Commerce dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(real, anonymized marketplace orders and reviews written in Portuguese).

## Architecture

```
 data/*.csv ──► [1] load-raw ──► raw_reviews, raw_orders, raw_customers      (BigQuery, raw layer)
                                      │
                                      ▼
                [2] enrich ──► Gemini (structured JSON, batched, retried)
                                      │
                                      ▼
                              enriched_reviews  +  pipeline_runs (run log)  (BigQuery)
                                      │
                                      ▼
                [3] views ──► review_insights view (joins reviews, orders, customers)
                                      │
                                      ▼
                [4] questions ──► business answers (SQL)      [5] evaluation ──► metrics
```

| Step | What it does | Code |
|---|---|---|
| Extract & load | Loads the raw CSVs into BigQuery with batch load jobs (idempotent) | `pipeline/extract.py` |
| Transform | Sends pending reviews to Gemini in batches and validates the JSON output | `pipeline/enrich.py`, `pipeline/schema.py` |
| Model | Analytics view joining enriched reviews with orders and customers | `sql/insights_view.sql` |
| Serve | Business questions in SQL | `sql/business_questions.sql` |
| Orchestrate | CLI + GitHub Actions (tests on every push, manual/scheduled pipeline run) | `run_pipeline.py`, `.github/workflows/` |
| Evaluate | LLM vs. star rating, vs. a TF-IDF baseline, plus hand-labeled topic accuracy | `evaluation/evaluate.py` |

## Design decisions

- **ELT with layers:** raw data lands untouched in BigQuery; enrichment and modeling happen on top of it,
  so any step can be re-run without re-extracting.
- **Incremental and idempotent:** each run only processes reviews that were not enriched yet
  (anti-join on `review_id`). Re-running never duplicates work, and reviews that fail are
  picked up automatically by the next run.
- **Batched LLM calls:** 20 reviews per request instead of one, cutting the number of calls
  (cost, latency and rate-limit pressure) by about 20x.
- **Structured outputs:** the model must answer with a JSON schema defined in pydantic
  (enums for sentiment, topic and urgency). Every item is validated; unknown, duplicated or
  missing ids are dropped and counted as failures instead of corrupting the table.
- **Resilience:** exponential backoff on `429`/`500`/`503`; a failed batch does not stop the run;
  results are saved per batch, so a crash loses at most one batch.
- **Observability:** every run writes counts, token usage and duration to `pipeline_runs`.
- **Batch loads, no streaming or DML:** the right pattern for batch pipelines, and it also works
  in the free BigQuery sandbox.

## Evaluation

Model `gemini-3.5-flash-lite`, 620 reviews enriched, evaluated on 2026-12-02.

**Pipeline**

| Metric | Value |
|---|---|
| Reviews enriched | 620 (0 failed) |
| LLM requests | 31 (20 reviews per request) |
| Tokens per review | ~85 input, ~87 output |
| Transient API errors (503) | 2, both recovered automatically by the retry logic |

**Quality**

| Task | Gemini (zero-shot) | TF-IDF + logistic regression (trained on 40,021 reviews) |
|---|---|---|
| Sentiment vs. star rating: accuracy | **0.823** | 0.785 |
| Sentiment vs. star rating: macro-F1 | 0.660 | 0.663 |
| Topic accuracy (50 hand-labeled reviews) | **0.90** | not possible without labeled data |

Takeaways: with no labeled examples, Gemini matches a supervised baseline trained on 40k reviews on
sentiment, and it also extracts topic, urgency and a summary, which the baseline cannot do. The weak
spot is the neutral class (25% recall): many 4-star reviews have a lukewarm text, so part of the error
comes from the star-based label itself. For sentiment alone, the classic model would be the cheaper choice.

**Business findings**

- "Wrong product / not as advertised" is the top complaint (38% of negative reviews) and has the lowest
  average rating (1.98 stars): a catalog and seller problem, not a logistics one.
- Delivery is the second (36% of negative reviews).
- Customers in RJ complain about delivery more than twice as often as in SP (19.4% vs. 8.8% of reviews).
  With 93 reviews from RJ this is an indication worth investigating with more data, not a conclusion.

Sentiment is checked against the customer's own star rating (1–2 negative, 3 neutral, 4–5 positive),
a free but noisy label: a 3-star review can be written in a clearly negative tone. The baseline is a
TF-IDF + logistic regression model trained on the reviews the LLM did not see. Topics have no automatic
label, so their accuracy comes from a hand-labeled sample.

## How to run

Requirements: Python 3.11+, the Google Cloud SDK (`gcloud`), a GCP project (the BigQuery sandbox
works, no billing needed) and a Gemini API key from Google AI Studio (free tier).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
gcloud auth application-default login
cp .env.example .env                              # add your API key and project ID

# download the Olist dataset from Kaggle and put these 3 files in data/:
#   olist_order_reviews_dataset.csv, olist_orders_dataset.csv, olist_customers_dataset.csv

python run_pipeline.py load-raw                   # 1. raw layer (run once)
python run_pipeline.py enrich --n 100             # 2. enrich 100 reviews (repeat to process more)
python run_pipeline.py views                      # 3. analytics view
python run_pipeline.py questions                  # 4. business questions
python evaluation/evaluate.py                     # 5. evaluation
pytest -q                                         # unit tests (no credentials needed)
```

`python run_pipeline.py run --n 100` runs steps 2–4 in one go; this is what the scheduled job runs.

## CI and scheduling

- `tests.yml` runs the unit tests on every push (no secrets needed).
- `scheduled-pipeline.yml` runs the pipeline on GitHub Actions. It needs the secrets `GOOGLE_API_KEY`,
  `GCP_PROJECT_ID` and `GCP_SA_KEY` (a service account with BigQuery Data Editor and Job User roles).
  It is manual by default; uncomment the `schedule` block to run it daily.

## In production I would

- Orchestrate with Cloud Composer (Airflow) or Cloud Scheduler + Cloud Run jobs instead of GitHub Actions.
- Call Gemini through Google Cloud (Vertex AI) so client data stays under the client's data agreements,
  and use batch prediction for large backfills.
- Authenticate CI with Workload Identity Federation instead of a service account key.
- Add data-quality checks (row counts, null rates, label drift) and alerts on the run log.
- For near-real-time reviews, switch the ingestion to Pub/Sub + Dataflow (streaming).

---
Data: Olist Brazilian E-Commerce Public Dataset (Kaggle). The CSV files are not included in this repository.
