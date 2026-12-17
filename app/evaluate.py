"""Run the labelled queries and score each mode: Recall@5, MRR@10, nDCG@10 (same formulas as hybrid-search).

Also: alpha sweep for the weighted mode, code-boost on/off per query type, and the extra checks
(must_outrank, answer in top 3, no stale text, deleted file not returned, low confidence).
"""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from app.search import search
from app.store import get_embeddings, serving_model

EXCLUDED_TYPES = {"no_answer", "bonus_ocr"}      # not counted in the averages (rule of the brief)
CHECKS = ("must_outrank", "answer_in_top3", "no_stale_text", "not_returned", "low_confidence")
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


# ---------------------------------------------------------------- metrics

def recall_at_k(ranked, relevant, k=5):
    rel = {d for d, g in relevant.items() if g >= 1}
    return len(rel & set(ranked[:k])) / len(rel) if rel else None


def mrr_at_k(ranked, relevant, k=10):
    rel = {d for d, g in relevant.items() if g >= 1}
    if not rel:
        return None
    return next((1 / rank for rank, d in enumerate(ranked[:k], start=1) if d in rel), 0.0)


def ndcg_at_k(ranked, relevant, k=10):
    gains = sorted((g for g in relevant.values() if g >= 1), reverse=True)
    if not gains:
        return None
    dcg = sum(relevant.get(d, 0) / math.log2(rank + 1) for rank, d in enumerate(ranked[:k], start=1))
    ideal = sum(g / math.log2(rank + 1) for rank, g in enumerate(gains[:k], start=1))
    return dcg / ideal


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 3) if values else None


def percentile(values, p):
    values = sorted(values)
    i = (len(values) - 1) * p / 100
    low, high = math.floor(i), math.ceil(i)
    return round(values[low] + (values[high] - values[low]) * (i - low), 1)


# ---------------------------------------------------------------- one query, one mode

def check_query(q: dict, mode: str, alpha=None, code_boost=True) -> dict:
    result = search(q["query"], mode=mode, k=10, filters=q.get("filters"), alpha=alpha, code_boost=code_boost)
    ranked = [r["doc_key"] for r in result["results"]]
    rel = q.get("relevant", {})
    row = {"id": q["id"], "type": q["type"], "ranked": ranked, "took_ms": result["took_ms"],
           "recall@5": recall_at_k(ranked, rel), "mrr@10": mrr_at_k(ranked, rel), "ndcg@10": ndcg_at_k(ranked, rel)}
    top3 = " ".join(r["content"] for r in result["results"][:3]).lower()
    top5 = " ".join(r["content"] for r in result["results"][:5]).lower()
    if q.get("must_outrank"):
        hi, lo = q["must_outrank"]["higher"], q["must_outrank"]["lower"]
        row["must_outrank"] = hi in ranked and (lo not in ranked or ranked.index(hi) < ranked.index(lo))
    if q.get("expected_answer_contains"):
        row["answer_in_top3"] = all(p.lower() in top3 for p in q["expected_answer_contains"])
    if q.get("must_not_contain"):
        row["no_stale_text"] = not any(p.lower() in top5 for p in q["must_not_contain"])
    if q.get("must_not_return"):
        row["not_returned"] = not any(d in ranked for d in q["must_not_return"])
    if q["type"] == "no_answer":
        row["low_confidence"] = result["low_confidence"]
    return row


def summarise(rows: list) -> dict:
    core = [r for r in rows if r["type"] not in EXCLUDED_TYPES]
    times = [r["took_ms"] for r in rows]
    summary = {"queries": len(core), "recall@5": mean(r["recall@5"] for r in core),
               "mrr@10": mean(r["mrr@10"] for r in core), "ndcg@10": mean(r["ndcg@10"] for r in core),
               "p50_ms": percentile(times, 50), "p95_ms": percentile(times, 95)}
    for check in CHECKS:
        values = [r[check] for r in rows if check in r]
        if values:
            summary[check] = f"{sum(values)}/{len(values)}"
    by_type = defaultdict(list)
    for r in core:
        by_type[r["type"]].append(r)
    summary["ndcg_by_type"] = {t: mean(r["ndcg@10"] for r in rs) for t, rs in sorted(by_type.items())}
    return summary


# ---------------------------------------------------------------- run everything

def run(queries_path: str, modes: list, out_path: str) -> dict:
    queries = [json.loads(line) for line in Path(queries_path).read_text().splitlines() if line.strip()]
    get_embeddings(serving_model()).embed_query("warm up")   # load the model first, not counted in query time
    if "rerank" in modes:
        search("warm up", mode="rerank", k=1)                # load the cross-encoder too

    results, extra = {}, {}
    for mode in modes:
        label = mode
        if mode == "weighted":                               # try every alpha, keep the best one
            sweep = {a: summarise([check_query(q, "hybrid", alpha=a) for q in queries]) for a in ALPHAS}
            best = max(ALPHAS, key=lambda a: (sweep[a]["ndcg@10"], sweep[a]["mrr@10"]))
            extra["alpha_sweep"], extra["best_alpha"] = sweep, best
            rows = [check_query(q, "weighted", alpha=best) for q in queries]
            label = f"weighted (alpha={best})"
        else:
            rows = [check_query(q, mode) for q in queries]
        results[label] = {"summary": summarise(rows), "rows": rows}

    if "hybrid" in modes:                                    # code boost evidence: hybrid with the boost off
        extra["code_boost_off"] = summarise([check_query(q, "hybrid", code_boost=False) for q in queries])

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(to_markdown(results, extra, queries_path))
    return {label: {k: v for k, v in d["summary"].items() if k != "ndcg_by_type"} for label, d in results.items()}


def to_markdown(results: dict, extra: dict, queries_path: str) -> str:
    lines = [f"# Evaluation ({queries_path})", "", f"Embedding model: {serving_model()}", "",
             "| Mode | Recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | checks |", "|---|---|---|---|---|---|---|"]
    for mode, data in results.items():
        s = data["summary"]
        checks = ", ".join(f"{c}={s[c]}" for c in CHECKS if c in s)
        lines.append(f"| {mode} | {s['recall@5']} | {s['mrr@10']} | {s['ndcg@10']} | {s['p50_ms']} | "
                     f"{s['p95_ms']} | {checks} |")

    types = sorted({t for d in results.values() for t in d["summary"]["ndcg_by_type"]})
    lines += ["", "## nDCG@10 by query type", "", "| Type | " + " | ".join(results) + " |",
              "|---|" + "---|" * len(results)]
    for t in types:
        lines.append(f"| {t} | " + " | ".join(str(d["summary"]["ndcg_by_type"].get(t, "-")) for d in results.values()) + " |")

    lines += ["", "## Rank of the first relevant document ('-' = not in top 10)", "",
              "| Query | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    for i, row in enumerate(next(iter(results.values()))["rows"]):
        cells = []
        for data in results.values():
            mrr = data["rows"][i]["mrr@10"]
            cells.append("n/a" if mrr is None else ("-" if mrr == 0 else str(round(1 / mrr))))
        lines.append(f"| {row['id']} ({row['type']}) | " + " | ".join(cells) + " |")

    if "alpha_sweep" in extra:
        lines += ["", f"## Alpha sweep (vector weight; best = {extra['best_alpha']})", "",
                  "| alpha | Recall@5 | MRR@10 | nDCG@10 |", "|---|---|---|---|"]
        for a, s in extra["alpha_sweep"].items():
            lines.append(f"| {a} | {s['recall@5']} | {s['mrr@10']} | {s['ndcg@10']} |")

    if "code_boost_off" in extra:
        hybrid = next(d["summary"] for label, d in results.items() if label == "hybrid")
        off = extra["code_boost_off"]
        lines += ["", "## Code-query boost (hybrid, BM25 weight x2 when the query looks like a code)", "",
                  "| Type | nDCG boost off | nDCG boost on |", "|---|---|---|"]
        for t in types:
            lines.append(f"| {t} | {off['ndcg_by_type'].get(t)} | {hybrid['ndcg_by_type'].get(t)} |")
        lines.append(f"| **all** | {off['ndcg@10']} | {hybrid['ndcg@10']} |")
    return "\n".join(lines) + "\n"
