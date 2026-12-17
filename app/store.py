"""The storage objects: embedding model, PGVector store, record manager, and the ACTIVE model.

One PGVector collection per embedding model ("northgate__baai_bge_small_en_v1_5").
The active model name is one row in the table rag_settings -> a model swap is one UPDATE.
"""
import re
import threading
import time
from functools import lru_cache

import psycopg
from langchain.indexes import SQLRecordManager
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

from app import config
from app.logger import LOGGER



# ---------------------------------------------------------------- plain SQL helper

def sql(query: str, params=()) -> list:
    url = config.DATABASE_URL.replace("+psycopg", "")       # plain psycopg URL
    with psycopg.connect(url) as conn:
        rows = conn.execute(query, params)
        return rows.fetchall() if rows.description else []


# ---------------------------------------------------------------- model, store, record manager

class BgeEmbeddings(HuggingFaceEmbeddings):
    """bge models want a short instruction in front of the QUESTION (not in front of the documents)."""

    def embed_query(self, text: str) -> list[float]:
        prompt = config.QUERY_PROMPT if "bge" in self.model_name.lower() else ""
        return super().embed_query(prompt + text)


@lru_cache(maxsize=4)
def get_embeddings(model: str) -> HuggingFaceEmbeddings:
    """Downloaded the first time into HF_HOME (/models volume). bge-small gives 384 numbers per text."""
    return BgeEmbeddings(model_name=model, encode_kwargs={"normalize_embeddings": True})


def collection_for(model: str) -> str:
    return f"{config.COLLECTION}__" + re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


@lru_cache(maxsize=4)
def get_vector_store(model: str) -> PGVector:
    """Postgres + pgvector. Creates its tables the first time. Metadata is stored as JSONB (filterable)."""
    return PGVector(embeddings=get_embeddings(model), collection_name=collection_for(model),
                    connection=config.DATABASE_URL, use_jsonb=True)


@lru_cache(maxsize=4)
def get_record_manager(model: str) -> SQLRecordManager:
    """Remembers which chunk ids came from which file -> re-ingest skips unchanged files, removes old chunks."""
    manager = SQLRecordManager(namespace=f"pgvector/{collection_for(model)}", db_url=config.DATABASE_URL)
    manager.create_schema()
    return manager


# ---------------------------------------------------------------- active model (for the zero-downtime swap)

_active_cache = {"model": None, "at": 0.0}


def active_model() -> str:
    """The model the data is indexed with. Read from the DB, cached for 2 seconds."""
    if time.time() - _active_cache["at"] > 2:
        sql("CREATE TABLE IF NOT EXISTS rag_settings (key text PRIMARY KEY, value text NOT NULL)")
        rows = sql("SELECT value FROM rag_settings WHERE key = 'embedding_model'")
        _active_cache.update(model=rows[0][0] if rows else config.EMBEDDING_MODEL, at=time.time())
    return _active_cache["model"]


def set_active_model(model: str) -> None:
    sql("""INSERT INTO rag_settings (key, value) VALUES ('embedding_model', %s)
           ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value""", (model,))
    _active_cache["at"] = 0.0


# The API sets this to True: a new model is then loaded in a background thread and the old one keeps
# answering until the new one is ready. The CLI loads synchronously (simple).
BACKGROUND_LOAD = False
_loaded, _loading = [], set()


def _load(model: str) -> None:
    get_embeddings(model).embed_query("warm up")
    get_vector_store(model)
    _loaded.append(model)
    _loading.discard(model)
    LOGGER.info("model ready: %s", model)


def serving_model() -> str:
    """The model to use for THIS request."""
    wanted = active_model()
    if wanted in _loaded:
        return wanted
    if not BACKGROUND_LOAD or not _loaded:
        _load(wanted)
        return wanted
    if wanted not in _loading:
        _loading.add(wanted)
        threading.Thread(target=_load, args=(wanted,), daemon=True).start()
        LOGGER.info("loading %s in the background; still serving %s", wanted, _loaded[-1])
    return _loaded[-1]


# ---------------------------------------------------------------- reading chunks with filters in SQL

def where_sql(conds: list) -> tuple[str, list]:
    """[(key, op, value)] -> SQL on the JSONB metadata column (the filter runs IN the database)."""
    parts, params = [], []
    for key, op, value in conds:
        if op == "$eq":
            parts.append("e.cmetadata->>%s = %s")
        elif op == "$ne":
            parts.append("coalesce(e.cmetadata->>%s, '') <> %s")
        elif op == "$gte":
            parts.append("(e.cmetadata->>%s)::bigint >= %s")
        else:                                                # $lte
            parts.append("(e.cmetadata->>%s)::bigint <= %s")
        params += [key, value]
    return "".join(f" AND {p}" for p in parts), params


def all_chunks(model: str, conds: list | None = None) -> list[Document]:
    """Chunks of one model's collection, filtered in SQL. BM25 is built from this list."""
    get_vector_store(model)                                  # makes sure the tables exist
    where, params = where_sql(conds or [])
    rows = sql(f"""SELECT e.id, e.document, e.cmetadata
                     FROM langchain_pg_embedding e
                     JOIN langchain_pg_collection c ON c.uuid = e.collection_id
                    WHERE c.name = %s{where}""", [collection_for(model), *params])
    return [Document(id=row[0], page_content=row[1], metadata=row[2]) for row in rows]


def reset() -> None:
    """Delete everything (all collections, record manager, settings): an empty start."""
    for table in ("langchain_pg_embedding", "langchain_pg_collection", "upsertion_record", "rag_settings"):
        sql(f"DROP TABLE IF EXISTS {table} CASCADE")
    get_vector_store.cache_clear()
    get_record_manager.cache_clear()
    _active_cache["at"] = 0.0
