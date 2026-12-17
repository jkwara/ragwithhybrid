"""Integration tests against the real Postgres (collection prefix "pytest", removed afterwards).

ingest -> re-ingest without duplicates -> update batch -> a few queries.
"""
import shutil
from pathlib import Path

import pytest

from app import config
from app.ingest import delete_document, ingest_folder
from app.search import search
from app.store import active_model, collection_for, get_vector_store, sql

pytestmark = pytest.mark.integration
DATA = Path("data/sample_data")
FILES = ["hr/leave_policy_2023.md", "hr/leave_policy_2025.md", "hr/leave_policy_2025_copy.md",
         "engineering/api_rate_limits.md", "engineering/postmortem_2025-07-02_label_timezone.md",
         "support/tickets.jsonl", "product/ng220_scanner_manual.pdf", "edge_cases/empty.txt"]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    assert config.COLLECTION == "pytest"
    root = tmp_path_factory.mktemp("corpus")
    for name in FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / "corpus" / name, root / name)
    yield root
    model = active_model()                                       # clean up: only the test collection
    get_vector_store(model).delete_collection()
    sql("DELETE FROM upsertion_record WHERE namespace = %s", (f"pgvector/{collection_for(model)}",))


def test_ingest_reports_duplicates_and_failures(corpus):
    report = ingest_folder(str(corpus))
    assert report["chunks_added"] > 0
    assert report["duplicates"] == [{"file": "hr/leave_policy_2025_copy.md", "same_as": "hr/leave_policy_2025.md"}]
    assert [f["file"] for f in report["failed"]] == ["edge_cases/empty.txt"]


def test_reingest_adds_nothing(corpus):
    report = ingest_folder(str(corpus))
    assert report["chunks_added"] == 0 and report["chunks_removed"] == 0
    assert report["chunks_unchanged"] > 0


def test_exact_code_and_current_version(corpus):
    top = search("E-4012", k=3)["results"]
    assert {"product/ng220_scanner_manual.pdf", "support/tickets.jsonl#TCK-10244"} & {r["doc_key"] for r in top[:2]}
    results = search("how many days of annual leave do I get", k=10)["results"]
    keys = [r["doc_key"] for r in results]
    assert keys[0] == "hr/leave_policy_2025.md"                  # current version first
    old = [r for r in results if r["doc_key"] == "hr/leave_policy_2023.md"]
    assert not old or old[0]["superseded"]                     # old version, if shown, is flagged


def test_filters_run_in_both_retrievers(corpus):
    results = search("customer impact", filters={"source": "support/tickets.jsonl", "priority": "urgent"})["results"]
    assert results and all(r["metadata"]["priority"] == "urgent" for r in results)


def test_update_batch(corpus):
    shutil.copy(DATA / "updates/engineering/api_rate_limits.md", corpus / "engineering/api_rate_limits.md")
    (corpus / "DELETED.txt").write_text("engineering/postmortem_2025-07-02_label_timezone.md\n")
    report = ingest_folder(str(corpus))
    assert report["chunks_removed"] > 0                         # old chunks of the changed file are gone
    assert report["deleted"][0]["chunks"] > 0
    top = search("Business plan requests per minute", k=5)["results"]
    text = " ".join(r["content"] for r in top)
    assert "900" in text and "600 | 20" not in text
    keys = [r["doc_key"] for r in search("labels printed with the wrong delivery date", k=10)["results"]]
    assert "engineering/postmortem_2025-07-02_label_timezone.md" not in keys


def test_delete_one_record(corpus):
    assert delete_document("support/tickets.jsonl#TCK-10244") == 1
    keys = [r["doc_key"] for r in search("E-4012", k=10)["results"]]
    assert "support/tickets.jsonl#TCK-10244" not in keys
