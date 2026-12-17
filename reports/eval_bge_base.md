# Evaluation (data/eval/queries.jsonl)

Embedding model: BAAI/bge-base-en-v1.5

| Mode | Recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | checks |
|---|---|---|---|---|---|---|
| vector | 0.971 | 0.915 | 0.906 | 32.5 | 40.6 | must_outrank=2/2, answer_in_top3=23/26, low_confidence=1/1 |
| hybrid | 0.989 | 0.96 | 0.957 | 43.1 | 51.0 | must_outrank=2/2, answer_in_top3=24/26, low_confidence=1/1 |
| rerank | 1.0 | 0.983 | 0.977 | 3100.5 | 3401.1 | must_outrank=2/2, answer_in_top3=24/26, low_confidence=1/1 |

## nDCG@10 by query type

| Type | vector | hybrid | rerank |
|---|---|---|---|
| exact_code | 0.795 | 1.0 | 1.0 |
| filtered | 1.0 | 1.0 | 1.0 |
| hybrid | 1.0 | 1.0 | 1.0 |
| semantic | 0.868 | 0.935 | 0.954 |
| structured | 1.0 | 1.0 | 1.0 |
| table | 1.0 | 1.0 | 1.0 |
| typo | 0.933 | 0.655 | 0.978 |
| versioned | 1.0 | 1.0 | 1.0 |

## Rank of the first relevant document ('-' = not in top 10)

| Query | vector | hybrid | rerank |
|---|---|---|---|
| q01 (exact_code) | 1 | 1 | 1 |
| q02 (semantic) | 2 | 1 | 1 |
| q03 (exact_code) | 3 | 1 | 1 |
| q04 (semantic) | 1 | 1 | 1 |
| q05 (versioned) | 1 | 1 | 1 |
| q06 (versioned) | 1 | 1 | 1 |
| q07 (table) | 1 | 1 | 1 |
| q08 (semantic) | 1 | 1 | 1 |
| q09 (exact_code) | 1 | 1 | 1 |
| q10 (semantic) | 1 | 1 | 1 |
| q11 (hybrid) | 1 | 1 | 1 |
| q12 (exact_code) | 1 | 1 | 1 |
| q13 (semantic) | 1 | 1 | 1 |
| q14 (semantic) | 1 | 1 | 1 |
| q15 (semantic) | 1 | 1 | 1 |
| q16 (semantic) | 1 | 1 | 1 |
| q17 (semantic) | 5 | 3 | 2 |
| q18 (semantic) | 1 | 1 | 1 |
| q19 (semantic) | 2 | 1 | 1 |
| q20 (semantic) | 1 | 1 | 1 |
| q21 (hybrid) | 1 | 1 | 1 |
| q22 (filtered) | 1 | 1 | 1 |
| q23 (filtered) | 1 | 1 | 1 |
| q24 (filtered) | 1 | 1 | 1 |
| q25 (structured) | 1 | 1 | 1 |
| q26 (semantic) | 1 | 1 | 1 |
| q27 (hybrid) | 1 | 1 | 1 |
| q28 (typo) | 1 | 2 | 1 |
| q29 (no_answer) | n/a | n/a | n/a |
| q30 (semantic) | 1 | 1 | 1 |
| q31 (bonus_ocr) | 1 | 1 | 1 |

## Code-query boost (hybrid, BM25 weight x2 when the query looks like a code)

| Type | nDCG boost off | nDCG boost on |
|---|---|---|
| exact_code | 1.0 | 1.0 |
| filtered | 1.0 | 1.0 |
| hybrid | 1.0 | 1.0 |
| semantic | 0.935 | 0.935 |
| structured | 1.0 | 1.0 |
| table | 1.0 | 1.0 |
| typo | 0.655 | 0.655 |
| versioned | 1.0 | 1.0 |
| **all** | 0.957 | 0.957 |
