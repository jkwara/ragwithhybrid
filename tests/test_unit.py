"""Unit tests: no database, no model. Loaders, chunker, hashing/filters, fusion, metrics."""
from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.evaluate import mrr_at_k, ndcg_at_k, recall_at_k
from app.ingest import split, split_table
from app.loaders import date_number, load_file
from app.search import conditions, is_code_query, pgvector_filter, rrf, tokenize

CORPUS = Path("data/sample_data/corpus")


# ---------------------------------------------------------------- loaders

def test_markdown_front_matter_and_sections():
    docs = load_file(CORPUS / "hr/leave_policy_2023.md", CORPUS)
    meta = docs[0].metadata
    assert meta["status"] == "superseded"
    assert meta["department"] == "HR"
    assert meta["date_num"] > 20000000
    assert any(d.metadata["section"] for d in docs)          # cut at headings


def test_csv_one_document_per_row():
    docs = load_file(CORPUS / "catalog/products.csv", CORPUS)
    keys = [d.metadata["doc_key"] for d in docs]
    assert "catalog/products.csv#NG-220-B" in keys
    assert all(d.metadata["doc_type"] == "product" for d in docs)


def test_jsonl_ticket_fields_are_filterable():
    docs = load_file(CORPUS / "support/tickets.jsonl", CORPUS)
    ticket = next(d for d in docs if d.metadata["doc_key"].endswith("#TCK-10244"))
    assert ticket.metadata["priority"] == "normal"
    assert ticket.metadata["status"] == "current"            # ticket status is kept as ticket_status
    assert ticket.metadata["ticket_status"] == "resolved"


def test_txt_header_is_read():
    meta = load_file(CORPUS / "security/incident_response_runbook.txt", CORPUS)[0].metadata
    assert meta["doc_type"] == "runbook"
    assert meta["date_num"] == 20250201


@pytest.mark.parametrize("name", ["edge_cases/empty.txt", "edge_cases/corrupted.pdf"])
def test_bad_files_raise(name):
    with pytest.raises(Exception):
        load_file(CORPUS / name, CORPUS)


def test_date_number():
    assert date_number("2025-03-11T09:20:00Z") == 20250311
    assert date_number(None) == 0


# ---------------------------------------------------------------- chunker

def test_table_split_keeps_header_on_every_piece():
    table = "| Plan | Limit |\n|---|---|\n" + "\n".join(f"| plan{i} | {i * 100} |" for i in range(200))
    pieces = split_table(table)
    assert len(pieces) > 1
    assert all(p.startswith("| Plan | Limit |\n|---|---|") for p in pieces)


def test_chunks_get_title_and_section_on_top():
    doc = Document(page_content="Up to 5 days can be carried over.",
                   metadata={"title": "Annual Leave Policy", "section": "Carry over", "doc_type": "policy"})
    assert split([doc])[0].page_content.startswith("Annual Leave Policy - Carry over\n")


def test_long_text_is_split_with_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = split([Document(page_content=text, metadata={"title": "T", "doc_type": "document"})])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 1200 + 10 for c in chunks)


# ---------------------------------------------------------------- tokenizer, filters

def test_tokenize_keeps_codes_whole():
    assert "ng-220-b" in tokenize("Scanner NG-220-B")
    assert "e-4012" in tokenize("error E-4012.")


def test_code_query_detection():
    assert is_code_query("E-4012")
    assert is_code_query("NG-220-B freezer")
    assert not is_code_query("how many days of annual leave")
    assert not is_code_query("ng220 batery replacment")


def test_filters():
    conds = conditions({"doc_type": "postmortem", "date_from": "2025-06-01"})
    assert ("date_num", "$gte", 20250601) in conds
    assert pgvector_filter(conds) == {"$and": [{"doc_type": {"$eq": "postmortem"}}, {"date_num": {"$gte": 20250601}}]}
    assert pgvector_filter([]) is None


# ---------------------------------------------------------------- fusion

def chunk(key):
    return Document(page_content=key, metadata={"doc_key": key})


def test_rrf_prefers_documents_found_by_both():
    bm25 = [(chunk("X"), 9.0), (chunk("A"), 5.0), (chunk("Y"), 4.0)]     # Y is #3
    vector = [(chunk("B"), 0.9), (chunk("C"), 0.8), (chunk("Y"), 0.7)]   # Y is #3
    rows = sorted(rrf(bm25, vector, 1, 1), key=lambda r: r["scores"]["rrf"], reverse=True)
    assert rows[0]["chunk"].metadata["doc_key"] == "Y"                   # 2/63 > 1/61


def test_rrf_one_entry_per_document():
    bm25 = [(chunk("X"), 9.0), (Document(page_content="x2", metadata={"doc_key": "X"}), 8.0), (chunk("Z"), 1.0)]
    rows = rrf(bm25, [], 1, 0)
    assert [r["chunk"].metadata["doc_key"] for r in rows] == ["X", "Z"]
    assert rows[1]["scores"]["bm25_rank"] == 2                           # second chunk of X did not take a rank


def test_rrf_weights():
    rows = {r["chunk"].metadata["doc_key"]: r for r in rrf([(chunk("X"), 1.0)], [(chunk("Y"), 0.9)], 2, 1)}
    assert rows["X"]["scores"]["rrf"] == pytest.approx(2 / 61)
    assert rows["Y"]["scores"]["rrf"] == pytest.approx(1 / 61)


# ---------------------------------------------------------------- metrics

def test_metrics():
    relevant = {"a": 2, "b": 1, "old": 0}
    assert recall_at_k(["x", "a", "b"], relevant) == 1.0
    assert mrr_at_k(["x", "a"], relevant) == 0.5
    assert ndcg_at_k(["a", "b"], relevant) == pytest.approx(1.0)
    assert recall_at_k(["x"], {}) is None
