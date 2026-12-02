-- Q: What do customers complain about most? (negative reviews by topic)
SELECT topic, COUNT(*) AS negative_reviews,
       ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
FROM `{project}.{dataset}.review_insights`
WHERE sentiment = 'negative'
GROUP BY topic
ORDER BY negative_reviews DESC;

-- Q: Which topics drag the star rating down the most? (average score by topic)
SELECT topic, COUNT(*) AS reviews, ROUND(AVG(review_score), 2) AS avg_score
FROM `{project}.{dataset}.review_insights`
GROUP BY topic
ORDER BY avg_score;

-- Q: Which states have the highest share of delivery complaints? (states with 20+ reviews)
SELECT customer_state, COUNT(*) AS reviews,
       ROUND(100 * COUNTIF(topic = 'delivery' AND sentiment = 'negative') / COUNT(*), 1) AS pct_delivery_complaints
FROM `{project}.{dataset}.review_insights`
WHERE customer_state IS NOT NULL
GROUP BY customer_state
HAVING COUNT(*) >= 20
ORDER BY pct_delivery_complaints DESC
LIMIT 10;

-- Q: How many high-urgency reviews are there, and on which topics?
SELECT topic, COUNT(*) AS high_urgency_reviews
FROM `{project}.{dataset}.review_insights`
WHERE urgency = 'high'
GROUP BY topic
ORDER BY high_urgency_reviews DESC;

-- Q: How much did the pipeline process, and at what cost in tokens? (run log)
SELECT COUNT(*) AS runs, SUM(reviews_enriched) AS reviews_enriched, SUM(reviews_failed) AS reviews_failed,
       SUM(llm_requests) AS llm_requests, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
       ROUND(SUM(duration_s), 1) AS total_seconds
FROM `{project}.{dataset}.pipeline_runs`;
