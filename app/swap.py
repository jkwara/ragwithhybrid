"""Embedding model swap without downtime.

Plan:
  1. Build a NEW collection for the new model next to the old one (old one keeps serving searches).
     LangChain's index() re-embeds every stored chunk into it.
  2. Switch the active model: one UPDATE of rag_settings (atomic).
  3. The running API sees the new value within 2 seconds, loads the new model in a background
     thread, and keeps answering with the old model + old collection until the new one is ready.
  4. The old collection is kept -> rollback = swap back (fast: nothing to re-embed).
Vectors of different models are never mixed: each collection has exactly one model.
"""
import time

from langchain.indexes import index
from langchain_core.documents import Document

from app.logger import LOGGER
from app.store import (active_model, all_chunks, collection_for, get_record_manager, get_vector_store,
                       set_active_model)



def swap_model(new_model: str) -> dict:
    old_model = active_model()
    if new_model == old_model:
        return {"model": new_model, "changed": False}
    start = time.perf_counter()

    new_collection = collection_for(new_model)              # part of the chunk id -> no clash with the old ids
    chunks = [Document(page_content=c.page_content, metadata={**c.metadata, "collection": new_collection})
              for c in all_chunks(old_model)]
    if not chunks:
        raise ValueError("nothing to re-index: ingest documents first")
    LOGGER.info("re-embedding %d chunks with %s", len(chunks), new_model)
    # cleanup="full": the new collection ends up with exactly these chunks (old leftovers removed)
    result = index(chunks, get_record_manager(new_model), get_vector_store(new_model),
                   cleanup="full", source_id_key="source")

    set_active_model(new_model)                              # the switch
    return {"old_model": old_model, "model": new_model, "changed": True, "chunks": len(chunks),
            "added": result["num_added"], "reused": result["num_skipped"], "removed": result["num_deleted"],
            "seconds": round(time.perf_counter() - start, 1)}
