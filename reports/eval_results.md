# Evaluation (data/eval/queries.jsonl)

Embedding model: BAAI/bge-small-en-v1.5

| Mode | Recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | checks |
|---|---|---|---|---|---|---|
| bm25 | 0.879 | 0.885 | 0.88 | 27.4 | 34.2 | must_outrank=2/2, answer_in_top3=22/26, low_confidence=1/1 |
| vector | 0.989 | 0.957 | 0.956 | 18.4 | 22.6 | must_outrank=2/2, answer_in_top3=23/26, low_confidence=1/1 |
| hybrid | 0.989 | 0.96 | 0.962 | 27.8 | 33.1 | must_outrank=2/2, answer_in_top3=24/26, low_confidence=1/1 |
| weighted (alpha=0.4) | 0.989 | 0.96 | 0.963 | 27.9 | 35.2 | must_outrank=2/2, answer_in_top3=24/26, low_confidence=1/1 |
| rerank | 1.0 | 0.983 | 0.977 | 3008.6 | 3325.4 | must_outrank=2/2, answer_in_top3=24/26, low_confidence=1/1 |

## nDCG@10 by query type

| Type | bm25 | vector | hybrid | weighted (alpha=0.4) | rerank |
|---|---|---|---|---|---|
| exact_code | 0.965 | 0.988 | 1.0 | 1.0 | 1.0 |
| filtered | 0.667 | 1.0 | 1.0 | 1.0 | 1.0 |
| hybrid | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| semantic | 0.903 | 0.917 | 0.945 | 0.949 | 0.954 |
| structured | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| table | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| typo | 0.0 | 0.936 | 0.655 | 0.655 | 0.978 |
| versioned | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

## Rank of the first relevant document ('-' = not in top 10)

| Query | bm25 | vector | hybrid | weighted (alpha=0.4) | rerank |
|---|---|---|---|---|---|
| q01 (exact_code) | 1 | 1 | 1 | 1 | 1 |
| q02 (semantic) | 1 | 2 | 1 | 1 | 1 |
| q03 (exact_code) | 1 | 1 | 1 | 1 | 1 |
| q04 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q05 (versioned) | 1 | 1 | 1 | 1 | 1 |
| q06 (versioned) | 1 | 1 | 1 | 1 | 1 |
| q07 (table) | 1 | 1 | 1 | 1 | 1 |
| q08 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q09 (exact_code) | 1 | 1 | 1 | 1 | 1 |
| q10 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q11 (hybrid) | 1 | 1 | 1 | 1 | 1 |
| q12 (exact_code) | 1 | 1 | 1 | 1 | 1 |
| q13 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q14 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q15 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q16 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q17 (semantic) | 6 | 4 | 3 | 3 | 2 |
| q18 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q19 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q20 (semantic) | 2 | 1 | 1 | 1 | 1 |
| q21 (hybrid) | 1 | 1 | 1 | 1 | 1 |
| q22 (filtered) | 1 | 1 | 1 | 1 | 1 |
| q23 (filtered) | - | 1 | 1 | 1 | 1 |
| q24 (filtered) | 1 | 1 | 1 | 1 | 1 |
| q25 (structured) | 1 | 1 | 1 | 1 | 1 |
| q26 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q27 (hybrid) | 1 | 1 | 1 | 1 | 1 |
| q28 (typo) | - | 1 | 2 | 2 | 1 |
| q29 (no_answer) | n/a | n/a | n/a | n/a | n/a |
| q30 (semantic) | 1 | 1 | 1 | 1 | 1 |
| q31 (bonus_ocr) | 1 | 1 | 1 | 1 | 1 |

## Alpha sweep (vector weight; best = 0.4)

| alpha | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|
| 0.1 | 0.937 | 0.937 | 0.937 |
| 0.2 | 0.971 | 0.957 | 0.955 |
| 0.3 | 0.989 | 0.96 | 0.959 |
| 0.4 | 0.989 | 0.96 | 0.963 |
| 0.5 | 0.989 | 0.96 | 0.962 |
| 0.6 | 0.989 | 0.96 | 0.96 |
| 0.7 | 0.989 | 0.96 | 0.96 |
| 0.8 | 0.989 | 0.96 | 0.96 |
| 0.9 | 0.989 | 0.96 | 0.962 |

## Code-query boost (hybrid, BM25 weight x2 when the query looks like a code)

| Type | nDCG boost off | nDCG boost on |
|---|---|---|
| exact_code | 1.0 | 1.0 |
| filtered | 1.0 | 1.0 |
| hybrid | 1.0 | 1.0 |
| semantic | 0.945 | 0.945 |
| structured | 1.0 | 1.0 |
| table | 1.0 | 1.0 |
| typo | 0.655 | 0.655 |
| versioned | 1.0 | 1.0 |
| **all** | 0.962 | 0.962 |
