-- Analytics layer: one row per enriched review, joined with order and customer data.
-- {project} and {dataset} are filled in by pipeline/views.py.
CREATE OR REPLACE VIEW `{project}.{dataset}.review_insights` AS
WITH reviews AS (
  SELECT
    review_id,
    ANY_VALUE(order_id) AS order_id,
    ANY_VALUE(review_score) AS review_score,
    ANY_VALUE(review_comment_message) AS comment,
    ANY_VALUE(review_creation_date) AS review_date
  FROM `{project}.{dataset}.raw_reviews`
  GROUP BY review_id
),
enriched AS (
  -- if a review was ever enriched twice, keep the latest result
  SELECT * EXCEPT (rn) FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY review_id ORDER BY processed_at DESC) AS rn
    FROM `{project}.{dataset}.enriched_reviews`
  ) WHERE rn = 1
)
SELECT
  e.review_id,
  r.review_score,
  r.comment,
  DATE(r.review_date) AS review_date,
  DATE_TRUNC(DATE(r.review_date), MONTH) AS review_month,
  c.customer_state,
  o.order_status,
  e.sentiment,
  e.topic,
  e.urgency,
  e.summary_en,
  e.model,
  e.processed_at
FROM enriched e
JOIN reviews r USING (review_id)
LEFT JOIN `{project}.{dataset}.raw_orders` o ON o.order_id = r.order_id
LEFT JOIN `{project}.{dataset}.raw_customers` c ON c.customer_id = o.customer_id;
