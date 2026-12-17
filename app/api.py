"""HTTP API. Swagger page: http://localhost:8100/docs"""
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app import config, rag, store
from app.logger import LOGGER
from app.ingest import delete_document, ingest_folder
from app.search import search

app = FastAPI(title="Northgate hybrid search (LangChain version)")


class IngestRequest(BaseModel):
    folder: str = Field("data/sample_data/corpus", description="Path INSIDE the container, under data/")
    deletions: Optional[str] = Field(None, description="Optional file listing files to delete. "
                                                       "Default: DELETED.txt in the folder, if present")
    model_config = {"json_schema_extra": {"example": {"folder": "data/sample_data/updates", "deletions": None}}}


class AnswerRequest(BaseModel):
    question: str = Field(..., examples=["How many days of annual leave do I get?"])
    department: Optional[str] = None
    doc_type: Optional[str] = None


@app.on_event("startup")
def warm_up():
    """Load the embedding model now (first time: download), so the first search is not slow."""
    store.serving_model()
    store.BACKGROUND_LOAD = True          # from now on a model swap loads in the background (no downtime)


@app.get("/health")
def health():
    return {"status": "ok", "active_model": store.active_model(), "serving_model": store.serving_model(),
            "llm_model": config.LLM_MODEL}


@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        report = ingest_folder(req.folder, req.deletions)
    except FileNotFoundError as exc:
        LOGGER.error("ingest failed: %s", exc)
        raise HTTPException(400, str(exc))
    LOGGER.info("ingest %s: added=%d unchanged=%d removed=%d failed=%d", req.folder, report["chunks_added"],
                report["chunks_unchanged"], report["chunks_removed"], len(report["failed"]))
    return report


@app.get("/search")
def do_search(q: str = Query(..., examples=["E-4012"]),
              mode: Literal["bm25", "vector", "hybrid", "weighted", "rerank"] = "hybrid",
              k: int = Query(10, ge=1, le=50),
              department: Optional[str] = None, doc_type: Optional[str] = None,
              source: Optional[str] = None, priority: Optional[str] = None,
              date_from: Optional[str] = Query(None, description="YYYY-MM-DD"),
              date_to: Optional[str] = Query(None, description="YYYY-MM-DD"),
              exclude_superseded: bool = False):
    filters = {"department": department, "doc_type": doc_type, "source": source, "priority": priority,
               "date_from": date_from, "date_to": date_to, "exclude_superseded": exclude_superseded}
    try:
        return search(q, mode, k, filters)
    except ValueError as exc:
        LOGGER.error("bad search request: %s", exc)
        raise HTTPException(400, str(exc))


@app.delete("/documents/{doc_id:path}")
def delete(doc_id: str):
    """doc_id = a file (engineering/api_rate_limits.md) or one record (support/tickets.jsonl#TCK-10244)."""
    removed = delete_document(doc_id)
    if not removed:
        LOGGER.error("delete: no chunks found for %s", doc_id)
        raise HTTPException(404, f"no chunks found for {doc_id}")
    LOGGER.info("deleted %s (%d chunks)", doc_id, removed)
    return {"doc_id": doc_id, "chunks_removed": removed}


@app.post("/answer")
def do_answer(req: AnswerRequest):
    try:
        return rag.answer(req.question, {"department": req.department, "doc_type": req.doc_type})
    except RuntimeError as exc:
        LOGGER.error("answer failed: %s", exc)
        raise HTTPException(503, str(exc))
