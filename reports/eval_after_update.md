# Evaluation (data/eval/queries_after_update.jsonl)

Embedding model: BAAI/bge-small-en-v1.5

| Mode | Recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | checks |
|---|---|---|---|---|---|---|
| hybrid | 1.0 | 1.0 | 1.0 | 30.6 | 38.1 | answer_in_top3=3/3, no_stale_text=2/2, not_returned=1/1 |

## nDCG@10 by query type

| Type | hybrid |
|---|---|
| after_update | 1.0 |

## Rank of the first relevant document ('-' = not in top 10)

| Query | hybrid |
|---|---|
| u01 (after_update) | 1 |
| u02 (after_update) | 1 |
| u03 (after_update) | 1 |
| u04 (after_update) | 1 |

## Code-query boost (hybrid, BM25 weight x2 when the query looks like a code)

| Type | nDCG boost off | nDCG boost on |
|---|---|---|
| after_update | 1.0 | 1.0 |
| **all** | 1.0 | 1.0 |
