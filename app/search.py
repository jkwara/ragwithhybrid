"""Search: BM25 (keywords) + PGVector (meaning), fused with RRF, optional cross-encoder rerank.

mode:
  bm25      keywords only (LangChain BM25Retriever / rank_bm25)
  vector    meaning only (PGVector, cosine)
  hybrid    RRF of both, equal weights (k=60)
  weighted  RRF with weights: vector = alpha, bm25 = 1 - alpha
  rerank    hybrid, then a cross-encoder re-scores the top 20
"""
import operator
import re
import time
from functools import lru_cache

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever

from app import config
from app.logger import LOGGER
from app.loaders import date_number
from app.store import all_chunks, get_vector_store, serving_model


MODES = ("bm25", "vector", "hybrid", "weighted", "rerank")
FILTER_KEYS = ("department", "doc_type", "source", "priority")


# ---------------------------------------------------------------- filters

def conditions(filters: dict) -> list:
    """{"doc_type": "postmortem", "date_from": "2025-06-01"} -> [(key, op, value), ...]"""
    filters = filters or {}
    conds = [("status", "$ne", "superseded")] if filters.get("exclude_superseded") else []
    for key in FILTER_KEYS:
        if filters.get(key):
            conds.append((key, "$eq", filters[key]))
    if filters.get("date_from"):
        conds.append(("date_num", "$gte", date_number(filters["date_from"])))
    if filters.get("date_to"):
        conds.append(("date_num", "$lte", date_number(filters["date_to"])))
    return conds


def pgvector_filter(conds: list):
    """Same conditions in PGVector's filter language: {"$and": [{"doc_type": {"$eq": "postmortem"}}, ...]}"""
    parts = [{key: {op: value}} for key, op, value in conds]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


# ---------------------------------------------------------------- the two retrievers

def tokenize(text: str) -> list:
    """Keep codes whole: 'NG-220-B' -> ['ng-220-b', 'ng', '220', 'b'], 'E-4012' -> ['e-4012', 'e', '4012']."""
    tokens = []
    for word in re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower()):
        tokens.append(word)
        if re.search(r"[-_.]", word):
            tokens += re.split(r"[-_.]", word)
    return tokens


def bm25_search(query: str, model: str, conds: list, k: int) -> list:
    """[(chunk, bm25 score)] best first. Chunks are filtered in SQL, then LangChain's BM25Retriever scores them."""
    chunks = all_chunks(model, conds)
    if not chunks:
        return []
    retriever = BM25Retriever.from_documents(chunks, k=k, preprocess_func=tokenize)
    words = tokenize(query)
    scores = retriever.vectorizer.get_scores(words)                # the score of every chunk
    # keep chunks that contain at least one query word. (Not "score > 0": in a small filtered set a word
    # that is in almost every chunk gets IDF <= 0 in rank_bm25, but the chunk still matches.)
    matched = [(doc, float(score)) for doc, score, freqs in zip(retriever.docs, scores, retriever.vectorizer.doc_freqs)
               if any(word in freqs for word in words)]
    return sorted(matched, key=lambda pair: pair[1], reverse=True)[:k]


def vector_search(query: str, model: str, conds: list, k: int) -> list:
    """[(chunk, cosine similarity)] best first. The filter runs inside Postgres."""
    hits = get_vector_store(model).similarity_search_with_score(query, k=k, filter=pgvector_filter(conds))
    return [(doc, 1 - distance) for doc, distance in hits]        # distance -> similarity


def best_per_document(hits: list) -> list:
    """Keep only the best chunk of each document (so a long document does not fill the list)."""
    seen, out = set(), []
    for doc, score in hits:
        if doc.metadata["doc_key"] not in seen:
            seen.add(doc.metadata["doc_key"])
            out.append((doc, score))
    return out


# ---------------------------------------------------------------- fusion

def rrf(bm25_hits: list, vector_hits: list, bm25_weight: float, vector_weight: float) -> list:
    """Weighted Reciprocal Rank Fusion: score = w_bm25/(60 + rank_bm25) + w_vector/(60 + rank_vector).
    Same formula as LangChain's EnsembleRetriever, written out so we can show the score breakdown
    and fuse per DOCUMENT (best chunk of each), not per chunk."""
    rows = {}
    for name, hits, weight in (("bm25", bm25_hits, bm25_weight), ("vector", vector_hits, vector_weight)):
        for rank, (doc, score) in enumerate(best_per_document(hits), start=1):
            row = rows.setdefault(doc.metadata["doc_key"], {"chunk": doc, "best_rank": rank, "scores": {"rrf": 0.0}})
            row["scores"][f"{name}_rank"] = rank
            row["scores"][f"{name}_score"] = round(score, 4)
            row["scores"]["rrf"] += weight / (config.RRF_C + rank)
            if rank < row["best_rank"]:                      # show the chunk from the list that ranked it higher
                row["chunk"], row["best_rank"] = doc, rank
    return list(rows.values())


def is_code_query(query: str) -> bool:
    """Looks like a code: letters and digits joined by '-', e.g. E-4012, NG-220-B, TCK-10244."""
    return bool(re.search(r"\b(?=[\w-]*\d)(?=[\w-]*[a-zA-Z])[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+\b", query))


@lru_cache(maxsize=1)
def get_reranker() -> HuggingFaceCrossEncoder:
    """Cross-encoder: reads question + chunk TOGETHER -> more accurate, but slow (~3 s for 20 on CPU)."""
    return HuggingFaceCrossEncoder(model_name=config.RERANK_MODEL)


# ---------------------------------------------------------------- search

def search(query: str, mode: str = "hybrid", k: int = 10, filters: dict | None = None,
           alpha: float | None = None, code_boost: bool = True) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if not query.strip():
        raise ValueError("query is empty")
    start = time.perf_counter()
    model, conds = serving_model(), conditions(filters)

    bm25_hits = bm25_search(query, model, conds, config.CANDIDATES) if mode != "vector" else []
    vector_hits = vector_search(query, model, conds, config.CANDIDATES)

    # 1. weights of the two lists
    if alpha is None:
        alpha = config.WEIGHTED_ALPHA if mode == "weighted" else 0.5
    bm25_w, vector_w = {"bm25": (1, 0), "vector": (0, 1)}.get(mode, (1 - alpha, alpha))
    code = code_boost and mode != "vector" and is_code_query(query)
    if code:
        bm25_w *= config.CODE_BM25_WEIGHT                    # a code like E-4012: trust keywords more

    # 2. fuse, then old versions lose half their score
    rows = rrf(bm25_hits, vector_hits, bm25_w, vector_w)
    rows = [r for r in rows if (mode != "bm25" or "bm25_rank" in r["scores"])
            and (mode != "vector" or "vector_rank" in r["scores"])]
    for r in rows:
        r["scores"]["final"] = r["scores"]["rrf"]
        if r["chunk"].metadata.get("status") == "superseded":
            r["scores"]["final"] *= config.SUPERSEDED_PENALTY
    rows.sort(key=lambda r: r["scores"]["final"], reverse=True)

    # 3. rerank: the cross-encoder re-scores the top 20 and decides the order
    if mode == "rerank" and rows:
        top = rows[:config.RERANK_TOP]
        scores = get_reranker().score([(query, r["chunk"].page_content) for r in top])
        for r, score in zip(top, scores):
            r["scores"]["rerank"] = round(float(score), 4)
            penalty = config.SUPERSEDED_PENALTY if r["chunk"].metadata.get("status") == "superseded" else 1
            r["scores"]["final"] = float(score) * penalty
        rows = sorted(top, key=lambda r: r["scores"]["final"], reverse=True) + rows[config.RERANK_TOP:]

    results = []
    for r in rows[:k]:
        meta = r["chunk"].metadata
        scores = {key: round(v, 5) if isinstance(v, float) else v for key, v in r["scores"].items()}
        results.append({"doc_key": meta["doc_key"], "chunk_id": r["chunk"].id, "title": meta.get("title"),
                        "section": meta.get("section"), "page": meta.get("page"),
                        "superseded": meta.get("status") == "superseded", "scores": scores,
                        "content": r["chunk"].page_content, "metadata": meta})

    # confidence: how close is the best chunk by meaning?
    top_similarity = round(vector_hits[0][1], 3) if vector_hits else 0.0
    took_ms = round((time.perf_counter() - start) * 1000, 1)
    LOGGER.info("search mode=%s q=%r results=%d sim=%.3f code=%s %.1f ms",
                mode, query, len(results), top_similarity, code, took_ms)
    return {"query": query, "mode": mode, "model": model, "code_query": code, "results": results,
            "top_similarity": top_similarity, "low_confidence": top_similarity < config.MIN_SIMILARITY,
            "took_ms": took_ms}
