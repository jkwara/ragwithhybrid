"""Ingest a folder: read -> split -> embed -> store, with LangChain's indexing API.

index(..., cleanup="incremental") gives us, without extra code:
  * unchanged file  -> skipped (nothing re-embedded)
  * changed file    -> new chunks added, old chunks of that file removed
A deletions file (default: DELETED.txt in the folder) lists files to remove.
"""
import hashlib
import re
from pathlib import Path

from langchain.indexes import index
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.logger import LOGGER
from app.loaders import SUPPORTED, load_file
from app.store import active_model, all_chunks, get_record_manager, get_vector_store, sql, collection_for


splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
TABLE_RE = re.compile(r"(?:^\|.*\|[ \t]*\n?)+", re.MULTILINE)      # a block of "| a | b |" lines


# ---------------------------------------------------------------- splitting

def split_table(table: str) -> list:
    """A big table is cut by rows; EVERY piece starts with the header row (so numbers keep their meaning)."""
    lines = table.strip().splitlines()
    header = lines[:2] if len(lines) > 1 and set(lines[1]) <= set("|-: ") else lines[:1]
    pieces, rows = [], []
    for row in lines[len(header):]:
        if rows and len("\n".join(header + rows + [row])) > config.CHUNK_SIZE:
            pieces.append("\n".join(header + rows))
            rows = []
        rows.append(row)
    return pieces + ["\n".join(header + rows)] if rows else pieces or [table]


def split_document(doc: Document) -> list:
    """Text goes to LangChain's RecursiveCharacterTextSplitter (paragraph -> line -> word);
    tables are split by split_table() so they are never cut in the middle of the header."""
    if len(doc.page_content) <= config.CHUNK_SIZE or not TABLE_RE.search(doc.page_content):
        return splitter.split_documents([doc])
    pieces, last = [], 0
    for match in TABLE_RE.finditer(doc.page_content):
        pieces += splitter.split_text(doc.page_content[last:match.start()])
        pieces += split_table(match.group())
        last = match.end()
    pieces += splitter.split_text(doc.page_content[last:])
    return [Document(page_content=p, metadata=dict(doc.metadata)) for p in pieces if p.strip()]


def split(docs: list) -> list:
    """Cut long text into chunks, then put "Title - Section" on top of each chunk (header preserve)."""
    chunks = [chunk for doc in docs for chunk in split_document(doc)]
    for chunk in chunks:
        meta = chunk.metadata
        if meta["doc_type"] not in ("ticket", "product"):    # records already contain their name
            header = meta["title"] + (f" - {meta['section']}" if meta.get("section") else "")
            if not chunk.page_content.startswith(header):
                chunk.page_content = f"{header}\n{chunk.page_content}"
    return chunks


# ---------------------------------------------------------------- delete

def _delete_ids(ids: list, model: str) -> int:
    if ids:
        get_vector_store(model).delete(ids=ids)
        get_record_manager(model).delete_keys(ids)
    return len(ids)


def delete_source(source: str) -> int:
    """Remove every chunk of one file (source = path relative to the ingest folder)."""
    model = active_model()
    return _delete_ids(get_record_manager(model).list_keys(group_ids=[source]), model)


def delete_document(doc_id: str) -> int:
    """doc_id = a file ("engineering/api_rate_limits.md") or one record ("support/tickets.jsonl#TCK-10244")."""
    if "#" not in doc_id:
        return delete_source(doc_id)
    model = active_model()
    rows = sql("""SELECT e.id FROM langchain_pg_embedding e JOIN langchain_pg_collection c ON c.uuid = e.collection_id
                   WHERE c.name = %s AND e.cmetadata->>'doc_key' = %s""", (collection_for(model), doc_id))
    return _delete_ids([r[0] for r in rows], model)


# ---------------------------------------------------------------- ingest

def ingest_folder(folder: str, deletions: str | None = None) -> dict:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"folder not found: {folder} (inside Docker use a path under data/)")
    deletions_file = Path(deletions) if deletions else root / "DELETED.txt"
    if deletions and not deletions_file.is_file():
        raise FileNotFoundError(f"deletions file not found: {deletions}")

    model = active_model()
    store, manager = get_vector_store(model), get_record_manager(model)
    report = {"model": model, "files": 0, "chunks_added": 0, "chunks_unchanged": 0, "chunks_removed": 0,
              "duplicates": [], "deleted": [], "failed": []}
    known = {c.metadata.get("file_hash"): c.metadata["source"] for c in all_chunks(model)}   # hash -> file

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.resolve() == deletions_file.resolve() or path.suffix.lower() not in SUPPORTED:
            continue
        source = path.relative_to(root).as_posix()
        report["files"] += 1
        try:
            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if known.get(file_hash, source) != source:       # same bytes already stored under another name
                report["duplicates"].append({"file": source, "same_as": known[file_hash]})
                continue
            chunks = split(load_file(path, root))
            for chunk in chunks:
                chunk.metadata["file_hash"] = file_hash
                # index() builds the chunk id from text + metadata. All collections share one table,
                # so the collection name must be part of it, or two models' chunks would get the same id.
                chunk.metadata["collection"] = collection_for(model)
            result = index(chunks, manager, store, cleanup="incremental", source_id_key="source")
            known[file_hash] = source
            report["chunks_added"] += result["num_added"]
            report["chunks_unchanged"] += result["num_skipped"]
            report["chunks_removed"] += result["num_deleted"]
            LOGGER.info("%s: %s", source, result)
        except Exception as exc:                              # one bad file must not stop the others
            LOGGER.error("failed %s: %s", source, exc)
            report["failed"].append({"file": source, "error": str(exc)})

    if deletions_file.is_file():
        for line in deletions_file.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                report["deleted"].append({"file": line.strip(), "chunks": delete_source(line.strip())})
    return report
