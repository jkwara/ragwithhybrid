# ragwithhybrid: Northgate Freight hybrid search, built with LangChain

This is the hybrid search and document ingestion pipeline from the assignment, built with **LangChain** parts:

- Postgres + pgvector (`PGVector`)
- `BM25Retriever`
- Reciprocal Rank Fusion (RRF)
- a cross-encoder reranker (`HuggingFaceCrossEncoder`)
- the LangChain indexing API for idempotent re-ingest
- `ChatOllama` for answers

It runs on a laptop with `docker compose`: CPU only, no paid APIs. A custom-SQL version of the same task is in `../hybrid-search`; section 9 compares the two.

---

## 1. Setup: from clone to results in about 10 minutes

You need Docker with the compose plugin (check with `docker compose version`) and about 6 GB of disk. `make` is optional: every target is also shown as a plain `docker compose` command below.

```bash
make up          # build + start db, api, ui. First start downloads the embedding model (~130 MB)
make ingest      # sample_data/corpus  -> database
make evaluate    # 31 queries x 5 modes -> reports/eval_results.md (first run downloads the reranker, ~1 GB)
make ingest-updates
make evaluate-updates   # after-update checks -> reports/eval_after_update.md
make test        # 23 unit + integration tests
```

Or run all of it from an empty database in one go: `make reproduce` (about 4 minutes once the models are downloaded).

**Without make** (for example on Windows): every target is one plain `docker compose` command.

```bash
docker compose up -d --build --wait                                         # = make up
docker compose exec app python main.py ingest data/sample_data/corpus       # = make ingest
docker compose exec app python main.py evaluate data/eval/queries.jsonl --modes bm25,vector,hybrid,weighted,rerank
docker compose exec app python main.py ingest data/sample_data/updates --deletions data/sample_data/updates/DELETED.txt
docker compose exec app python main.py evaluate data/eval/queries_after_update.jsonl --modes hybrid --out reports/eval_after_update.md
docker compose exec app pytest -q                                           # = make test
```

| What | Where |
|---|---|
| Swagger (API) | http://localhost:8100/docs |
| UI with score breakdown | http://localhost:8601 |
| Postgres | localhost:5435, user/password/db `rag` |

The ports are different from hybrid-search (5434 / 8000 / 8501), so both can run together.

### Model download (one time)

Models are **not** in git. They download automatically on first use and stay in Docker volumes:

| Model | When | Volume |
|---|---|---|
| `BAAI/bge-small-en-v1.5` (embeddings, 384 dim) | first `make up` (API warm-up) | `models` |
| `BAAI/bge-reranker-base` (cross-encoder) | first `rerank` search / `make evaluate` | `models` |
| `qwen2.5:1.5b` (LLM, optional) | `make llm` | `ollama` |

If hybrid-search already downloaded the LLM, you can reuse it: `OLLAMA_VOLUME=hybrid-search_ollama make llm`.

### All commands

| make | the same command without make | does |
|---|---|---|
| `make ingest FOLDER=data/my_docs` | `docker compose exec app python main.py ingest data/my_docs` | ingest your folder. The path is **inside** the container (`./data` → `/app/data`) |
| `make ingest-updates` | `... ingest data/sample_data/updates --deletions data/sample_data/updates/DELETED.txt` | changed + new files + deletions |
| `make search Q="E-4012" MODE=rerank` | `... search "E-4012" --mode rerank --k 5 --filter department=HR` | ranked results with the score breakdown |
| `make evaluate` | `... evaluate data/eval/queries.jsonl --modes bm25,vector,hybrid,weighted,rerank` | metrics → `reports/eval_results.md` |
| `make answer Q="..."` / `make answers` | `... answer "..."` / `... answers` | LLM answer / 5 answers + 1 decline → `reports/answers.md` |
| `make swap-model MODEL=BAAI/bge-base-en-v1.5` | `... swap-model BAAI/bge-base-en-v1.5` | re-index with a new model, no downtime |
| `make up` | `docker compose up -d --build --wait` | build + start db, api, ui; waits until they are healthy |
| `make evaluate-updates` | `... evaluate data/eval/queries_after_update.jsonl --modes hybrid --out reports/eval_after_update.md` | the 4 after-update checks |
| `make test` | `docker compose exec app pytest -q` | unit + integration tests |
| `make llm` | `docker compose --profile llm up -d ollama` + `docker compose exec ollama ollama pull qwen2.5:1.5b` | start the local LLM (optional) |
| `make reset` | `... reset` | empty the DB (tables are created again on the next ingest) |
| `make down` | `docker compose down` | stop (data is kept) |
| `make clean` | `docker compose down -v` | stop and delete all volumes (database, models) |
| `make logs` | `docker compose logs -f app` | follow the API log |

`...` = `docker compose exec app python main.py`.

### Look at the data (pgAdmin or psql)

Postgres is published on **localhost:5435** (user, password and database are all `rag`).

**pgAdmin 4:** right-click *Servers* → *Register* → *Server…*
- *General* tab: Name `ragwithhybrid`
- *Connection* tab: Host `localhost`, Port `5435`, Maintenance database `rag`, Username `rag`, Password `rag`, and turn on *Save password* (otherwise you get `fe_sendauth: no password supplied`).

If pgAdmin runs on another computer, use this machine's IP instead of `localhost`. If pgAdmin runs inside Docker, use `host.docker.internal`.

The tables are under *rag → Schemas → public → Tables*. LangChain creates them on the first ingest, so a fresh database has none.

**psql, without installing anything:** `docker compose exec db psql -U rag -d rag`

Useful queries:

```sql
-- chunks per collection (one collection per embedding model)
SELECT c.name, count(*) FROM langchain_pg_embedding e
JOIN langchain_pg_collection c ON c.uuid = e.collection_id GROUP BY 1;

-- every document with its metadata
SELECT DISTINCT cmetadata->>'doc_key' AS doc, cmetadata->>'department' AS dept,
       cmetadata->>'doc_type' AS type, cmetadata->>'status' AS status
FROM langchain_pg_embedding ORDER BY 1;

-- a few chunks: text, section, vector size (384 for bge-small)
SELECT left(document, 100), cmetadata->>'section', vector_dims(embedding)
FROM langchain_pg_embedding LIMIT 10;

-- record manager: chunks per file (used for re-ingest and deletions)
SELECT group_id, count(*) FROM upsertion_record GROUP BY 1 ORDER BY 1;

-- the active embedding model
SELECT * FROM rag_settings;
```

### REST (same behaviour as the CLI, JSON)

```bash
curl -X POST localhost:8100/ingest -H 'Content-Type: application/json' -d '{"folder": "data/sample_data/corpus"}'
curl -X POST localhost:8100/ingest -H 'Content-Type: application/json' \
     -d '{"folder": "data/sample_data/updates", "deletions": "data/sample_data/updates/DELETED.txt"}'
curl "localhost:8100/search?q=what%20went%20wrong&mode=hybrid&k=5&department=Engineering&doc_type=postmortem"
curl -X DELETE "localhost:8100/documents/support/tickets.jsonl%23TCK-10244"     # one record (# = %23)
curl -X DELETE "localhost:8100/documents/engineering/api_rate_limits.md"        # a whole file
curl -X POST localhost:8100/answer -H 'Content-Type: application/json' -d '{"question": "How many days of annual leave do I get?"}'
curl localhost:8100/health
```

`GET /search` takes these filters: `department`, `doc_type`, `source`, `priority`, `date_from` and `date_to` (YYYY-MM-DD), and `exclude_superseded`.

CLI exit codes: 0 = ok, 2 = bad input (missing folder, bad mode), 1 = other error.

---

## 2. Architecture

```
                 make up → docker compose → Dockerfile → run_docker.sh
                                                     ├─ "api" → main.py serve → app/api.py  (FastAPI :8100)
                                                     └─ "ui"  → app/ui.py      (Streamlit :8601) ──HTTP──┐
                                                                                                        │
 INGEST  main.py ingest / POST /ingest                                                                  │
   folder ─► loaders.py ─────────────► ingest.py split() ──────────► LangChain index() ─────► PGVector  │
            PyMuPDFLoader (+OCR)        RecursiveCharacterTextSplitter  record manager:        (Postgres │
            BSHTMLLoader, Docx2txt      tables split by row + header    skip unchanged,         +pgvector)│
            TextLoader, Markdown        "Title - Section" on top        replace changed,                 │
            headers, CSV/JSONL rows     sha256 duplicate check          delete listed files              │
                                                                                                        │
 SEARCH  main.py search / GET /search  ◄────────────────────────────────────────────────────────────────┘
   query ─► filters (SQL on JSONB) ─┬─► BM25Retriever over filtered chunks ─┐
                                    └─► PGVector cosine search (filtered) ──┴─► best chunk per document
            ─► weighted RRF (k=60, BM25 x2 for code queries) ─► superseded x0.5
            ─► [rerank: bge-reranker-base re-scores the top 20] ─► top k + score breakdown + low-confidence flag

 ANSWER  POST /answer: hybrid top 5 ─► low confidence? decline : prompt | ChatOllama | parser ─► answer [n] + chunk ids
 SWAP    main.py swap-model: re-embed into a new collection ─► UPDATE rag_settings ─► API loads the new model in background
```

### Code: about 1100 lines (read in this order)

```
Dockerfile, run_docker.sh, main.py      start chain + CLI
app/config.py      every setting (env variables)
app/loaders.py     file -> LangChain Documents + metadata (7 formats, OCR)
app/store.py       embeddings, PGVector, record manager, active model, chunks with SQL filters
app/ingest.py      table-aware split, header preserve, index(), delete
app/search.py      filters, BM25, vector, RRF, code boost, superseded penalty, rerank
app/rag.py         LLM answer + answers report
app/swap.py        zero-downtime model swap
app/evaluate.py    metrics, alpha sweep, code-boost comparison
app/api.py, app/ui.py
tests/             unit (no DB) + integration (real DB, own collection)
```

---

## 3. Database schema

LangChain creates and owns the tables, so the schema is under version control **as code** (`langchain-postgres` is pinned in `requirements.txt`). There are no separate SQL migration files.

| Table | Created by | Columns that matter |
|---|---|---|
| `langchain_pg_collection` | PGVector | `uuid`, `name` = one collection per embedding model, e.g. `northgate__baai_bge_small_en_v1_5` |
| `langchain_pg_embedding` | PGVector | `id` (chunk id), `collection_id` → collection, `embedding vector` (no fixed size, so 384 and 768 models can share the table), `document` (chunk text), `cmetadata jsonb` (all metadata below; GIN index `ix_cmetadata_gin`, created by PGVector) |
| `upsertion_record` | SQLRecordManager | `key` (chunk id), `namespace` (per collection), `group_id` (= source file), `updated_at`. This is how re-ingest knows what came from which file |
| `rag_settings` | app/store.py | `key='embedding_model'`, `value` = the active model; the swap changes this one row |

Chunk metadata (JSONB):

| Field | Meaning |
|---|---|
| `source` | file path, e.g. `hr/leave_policy_2025.md` |
| `doc_key` | document id; `file#id` for CSV/JSONL records |
| `title`, `section`, `page` | where the chunk comes from |
| `department`, `doc_type` | for filters |
| `status` | `current` or `superseded` |
| `date_num` | yyyymmdd as an int, for date filters |
| `version`, `priority`, `ticket_status`, `sku`, `warehouse` … | record and document fields |
| `file_hash` | sha256 of the file, for duplicate detection |
| `ocr` | true when the text came from OCR |
| `collection` | part of the chunk id (see section 8) |

---

## 4. Choices and reasons

### Parsing
LangChain loaders do the reading, and `loaders.py` adds the metadata we filter on.

| Format | How it is read |
|---|---|
| Markdown | YAML front matter (title, department, doc_type, status, dates) + `MarkdownHeaderTextSplitter` (cut at `#`/`##`/`###`) |
| TXT | first line = title; `Version:` and `Effective:` are read |
| PDF | `PyMuPDFLoader`, one Document per page; if there is no text at all → `extract_images=True` (RapidOCR) |
| HTML | `BSHTMLLoader` |
| DOCX | `Docx2txtLoader` |
| CSV / JSONL | one Document per row, `doc_key = file#first-column` |

Folder → department (`hr` → HR) when the file doesn't say.

### Chunking
- **Size:** 1200 characters (about 300 tokens, well under bge's 512-token limit), with 150 characters of overlap (one or two sentences).
- **Splitter:** `RecursiveCharacterTextSplitter` cuts at paragraph, then line, then word.
- **Never across a heading or page:** the Markdown header splitter cuts first, and each PDF page is its own Document.
- **Tables:** a big markdown table is split **by rows, and every piece repeats the header row** (`split_table`), so `| Enterprise | 900 |` never loses its column names.
- **Header preserve:** every chunk starts with `Title - Section`, which helps both BM25 and the embedding ("Up to 5 days…" now carries "Annual Leave Policy - Carry over").
- **Records** (tickets, products) are one chunk each.

### Fusion
- BM25 and vector each return 50 chunks. Each list keeps only the **best chunk per document**, then **RRF** is applied: `score = w_bm25/(60+rank_bm25) + w_vec/(60+rank_vec)`.
- **Why RRF:** BM25 scores (~0–15) and cosine (0–1) are on different scales; RRF only uses ranks, so it needs no score normalisation. k=60 is the standard value from the RRF paper.
- **Why per document before fusion:** LangChain's `EnsembleRetriever` fuses **chunks**. In the first version of this project that let BM25's noisy chunks push the right product down for the typo query q28. Fusing per document fixed it (hybrid nDCG 0.944 → 0.962). The formula is written out in `rrf()` (12 lines), so the score breakdown can be returned.
- **Weighted mode:** the same RRF with weights `1-alpha` / `alpha`. The best alpha from the sweep is 0.4.
- **Code queries** (`E-4012`, `NG-220-B`, `TCK-10244`: letters and digits joined by `-`) get a ×2 BM25 weight.
- **Old versions** (`status: superseded`) keep half their score. They stay findable and are flagged `superseded: true`; `exclude_superseded=true` hides them.
- **Low confidence:** if the best cosine similarity is below 0.62, the result is flagged and the LLM declines.

### Filters in the database
- Vector side: the PGVector JSONB filter (`{"$and": [{"doc_type": {"$eq": …}}]}`) runs in Postgres.
- BM25 side: the chunks are loaded with the **same conditions in SQL** (`where_sql`). BM25 then only scores chunks that already passed the filter.

---

## 5. Results (from `make reproduce`, Intel Core i5-13400 CPU, no GPU, warm service)

29 of the 31 queries are counted (`no_answer` and `bonus_ocr` are left out of the averages, as the brief says). Full tables are in [reports/eval_results.md](reports/eval_results.md).

| Mode | Recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 latency (ms) |
|---|---|---|---|---|---|
| BM25 only | 0.879 | 0.885 | 0.880 | 27 | 34 |
| Vector only | 0.989 | 0.957 | 0.956 | 18 | 23 |
| **Hybrid (RRF, k=60)** | **0.989** | **0.960** | **0.962** | 28 | 33 |
| Hybrid (weighted, best alpha = 0.4) | 0.989 | 0.960 | 0.963 | 28 | 35 |
| Hybrid + rerank (bonus) | 1.000 | 0.983 | 0.977 | 3009 | 3325 |

| Check | BM25 | Vector | Hybrid | Weighted | Rerank |
|---|---|---|---|---|---|
| must_outrank (current leave policy first) | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| expected answer in top-3 chunks | 22/26 | 23/26 | 24/26 | 24/26 | 24/26 |
| no_answer flagged low confidence (q29) | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |

After the update batch ([reports/eval_after_update.md](reports/eval_after_update.md)), u01–u04 **all pass**:
- Recall@5, MRR and nDCG are all 1.0.
- The new limits are found (900, 10 minutes), and the old text (`600 | 20`, `15 minutes`) is gone.
- The deleted postmortem is not returned.
- The new parental-leave policy is found.

nDCG@10 by query type:

| Type (n) | BM25 | Vector | Hybrid | Weighted | Rerank |
|---|---|---|---|---|---|
| exact_code (4) | 0.965 | 0.988 | 1.0 | 1.0 | 1.0 |
| filtered (3) | 0.667 | 1.0 | 1.0 | 1.0 | 1.0 |
| semantic (14) | 0.903 | 0.917 | 0.945 | 0.949 | 0.954 |
| typo (1) | 0.0 | 0.936 | 0.655 | 0.655 | 0.978 |
| hybrid, structured, table, versioned | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

### Where each mode wins and loses
- **BM25:**
  - Wins on exact codes: q01 `E-4012`, q03 `NG-220-B` (with no confusion with `NG-220-A` or `NG-220-BAT`), and the ticket-id queries. The tokenizer keeps `ng-220-b` as one token.
  - Loses on q28 (`ng220 batery replacment`): the typos match no words.
  - Loses on q23 (`incident` filtered to postmortems after June 2025): the only matching postmortem never uses the word "incident" in its text (only the front matter key `incident_date`). So keyword search **correctly** finds nothing.
  - Ranks the right ticket 6th on q17, where the words are different from the document's.
- **Vector:**
  - Wins on meaning and typos: q28 at rank 1, q20.
  - Slightly weaker on codes: on q02 the right document is 2nd, and exact_code is 0.988.
- **Hybrid:**
  - Gets the best of both: exact_code 1.0 and filtered 1.0, and q02 is back to rank 1.
  - q28 is rank 2, because BM25 contributes nothing useful for typos and the RRF score of the top vector hit is shared with BM25-only documents.
  - q17 stays at rank 3 (both retrievers are weak on it).
- **Weighted (0.4):** practically the same as hybrid (+0.001). The sweep is flat from 0.3 to 0.9, so equal weights are a safe default.
- **Rerank:**
  - Fixes q28 (2 → 1) and q17 (3 → 2), and reaches Recall@5 = 1.0.
  - Costs about 3 s per query on CPU (20 pairs through a 278M-parameter cross-encoder). That's fine for an analyst tool, but too slow as the default for interactive search.

---

## 6. Bonus items: evidence

| Bonus | Evidence |
|---|---|
| **Cross-encoder rerank** (`bge-reranker-base`, fused top 20) | nDCG 0.962 → **0.977**, MRR 0.960 → 0.983, Recall@5 0.989 → 1.0; fixes q28 and q17. **Cost:** p50 28 ms → ~3000 ms |
| **OCR for image-only PDFs** | `warranty_card_scanned.pdf` has no text layer, so `PyMuPDFLoader(extract_images=True)` (RapidOCR) is used. **q31 (bonus_ocr) passes: rank 1 in every mode.** It also adds the warranty card to q30's results |
| **Code-query detection** | `is_code_query()` → BM25 ×2. Per-type nDCG before/after: **no change** (all code queries are already rank 1 without it). It makes the lead of rank 1 over rank 2 bigger: `TCK-10244` 0.0000 → 0.0003, `NG-220-B` 0.0005 → 0.0008, `E-4012` 0.0003 → 0.0004. It's a safety margin, not a metric gain. See the table at the end of `reports/eval_results.md` |
| **Local LLM answers** | [reports/answers.md](reports/answers.md): 5 answers citing `[n]` + **chunk ids**, and "Is gym membership reimbursed?" → declined (similarity 0.609 < 0.62), without calling the LLM |
| **Web UI with score breakdown** | http://localhost:8601: a table with final score, BM25 rank + score, vector rank + similarity, rerank score, and the superseded flag |
| **Embedding model swap** | `make swap-model MODEL=…` (`app/swap.py`). Evidence below |

### Model swap: plan and evidence
1. Re-embed every stored chunk into a **new collection** for the new model. The old collection keeps serving.
2. `UPDATE rag_settings` switches the active model in one atomic step.
3. The API notices within 2 s, loads the new model in a **background thread**, and keeps answering with the old model until the new one is ready.
4. The old collection is kept, so rollback is just another swap. Nothing is re-embedded: the record manager skips all 79 chunks, and it took 9 s.

Test, from bge-small (384 dim) to bge-base (768 dim), with a search every 0.3 s during the swap:

- **230 requests, 0 failed.**
- 172 requests were served by bge-small, then 58 by bge-base (the switch happened with no gap).
- The re-index took 53 s, including the first download.

**Does a bigger model help?** ([reports/eval_bge_base.md](reports/eval_bge_base.md))

| Model | Vector nDCG | Hybrid nDCG | Hybrid p50 |
|---|---|---|---|
| bge-small, 384 dim | **0.956** | **0.962** | 28 ms |
| bge-base, 768 dim | 0.906 | 0.957 | 43 ms |

Bigger is **not** better on this corpus: it's slower and slightly worse. The default stays bge-small.

---

## 7. Tests

Run `make test`, which runs `pytest` in the app container: **23 tests, about 8 s**.

- **Unit tests** (`tests/test_unit.py`, no DB):
  - loaders: md front matter, CSV/JSONL records, txt header, empty/corrupted files raise an error
  - chunker: table header on every piece, title/section prefix, overlap split
  - tokenizer, code detection, filters
  - RRF: both-lists wins, one entry per document, weights
  - metrics
- **Integration tests** (`tests/test_integration.py`, real Postgres, in a separate `pytest` collection that is removed afterwards):
  - ingest with a duplicate and a failure
  - re-ingest adds nothing
  - exact code + current version first
  - filters
  - the update batch (no stale text, deleted file gone)
  - deleting one record

---

## 8. Known limitations
- **No HNSW index.** langchain-postgres 0.0.12 creates the `embedding` column without a fixed size, so 384- and 768-dim models can share it, but pgvector can only build HNSW on a fixed-size column. With 80 chunks the exact scan in Postgres takes about 6 ms. At 1M+ chunks, I would use one table per model with `vector(384)` + HNSW (for example the newer `PGVectorStore` with `HNSWIndex`).
- **BM25 runs in Python.** The chunks are filtered in SQL, but the BM25 index is rebuilt for every query. That's fine for hundreds of chunks, but not for millions; there I would use Postgres full-text search (`tsvector` + GIN), as hybrid-search does.
- **Chunk ids and the collection.** `index()` builds chunk ids from text + metadata, and all collections share one table. So the collection name is stored in the metadata; otherwise two models' chunks would get the same id and overwrite each other (a bug found by the integration tests).
- **One file is one source.** A JSONL/CSV file is re-indexed as a whole group; unchanged rows are skipped by hash, so nothing is re-embedded unnecessarily.
- **Duplicate detection is per file** (sha256 of the bytes), not near-duplicate.
- **The rerank latency** (~3 s on CPU) needs a GPU or a smaller cross-encoder for interactive use.
- **The LLM** (qwen2.5 1.5B) sometimes adds details. Answers always show their sources, so users can check them.
- **Query labels:** I did not change any label. q23 can't be answered by keywords alone (see section 5); I think that is intended, since the filter does the work.

## 9. Compared with the custom version (`../hybrid-search`)

| | hybrid-search (own SQL) | ragwithhybrid (LangChain) |
|---|---|---|
| Hybrid R@5 / MRR / nDCG | 1.0 / 1.0 / 0.983 | 0.989 / 0.960 / 0.962 |
| Rerank nDCG | 0.980 | 0.977 |
| Hybrid p50 | ~12 ms | ~28 ms |
| BM25 | Postgres full-text + GIN | rank_bm25 in Python |
| Vector index | HNSW (m=16, ef=64) | exact scan |
| Re-ingest bookkeeping | own tables | `index()` + `SQLRecordManager` |
| Python code | ~3000 lines | ~1100 lines |

LangChain gave about 3× less code for the same features. The custom version is a little more accurate and faster, because it controls BM25 (SQL, stemming) and the indexes.

## 10. With 2 more days
1. HNSW index with a fixed-size column per model, and BM25 in Postgres full-text search, to remove both scale limits.
2. Rerank only when hybrid is unsure (small gap between rank 1 and rank 2), so most queries stay at about 30 ms.
3. A faster reranker (`bge-reranker-v2-m3` int8, or `ms-marco-MiniLM`), with latency measured.
4. More evaluation queries (typos, multi-hop) and a CI job that fails when nDCG drops.
5. Near-duplicate detection (MinHash) and per-row record updates.

## 11. How AI assistants were used
Claude Code was used to write the code, the tests and this README. Every number in this README comes from the reports that `make reproduce`, `make answers` and the swap test produced (see `reports/`).
