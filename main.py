"""Command line. Every feature starts here.

  python main.py serve                                     start the API (Swagger on /docs)
  python main.py ingest data/sample_data/corpus [--deletions FILE]
  python main.py search "E-4012" --mode hybrid --k 5 --filter department=HR
  python main.py evaluate data/eval/queries.jsonl --modes bm25,vector,hybrid,weighted,rerank
  python main.py answer "how many days of annual leave do I get"
  python main.py answers                                   5 answers + 1 decline -> reports/answers.md
  python main.py delete engineering/api_rate_limits.md
  python main.py swap-model BAAI/bge-base-en-v1.5
  python main.py reset
Exit codes: 0 ok, 2 bad input, 1 other error.
"""
import argparse
import json
import sys

from app.logger import LOGGER


def show(data):
    LOGGER.info("result:\n%s", json.dumps(data, indent=2, ensure_ascii=False, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py")
    sub = parser.add_subparsers(dest="command", required=True)
    #api
    sub.add_parser("serve")
    #ingest
    p = sub.add_parser("ingest")
    p.add_argument("folder")
    p.add_argument("--deletions", help="file listing files to delete (default: DELETED.txt in the folder)")
    #retrival
    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--mode", default="hybrid", choices=["bm25", "vector", "hybrid", "weighted", "rerank"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--filter", action="append", default=[], help="key=value, e.g. department=HR")
    #evaluate
    p = sub.add_parser("evaluate")
    p.add_argument("queries", nargs="?", default="data/eval/queries.jsonl")
    p.add_argument("--modes", default="bm25,vector,hybrid,weighted,rerank")
    p.add_argument("--out", default="reports/eval_results.md")
    #llm implementation
    p = sub.add_parser("answer")
    p.add_argument("question")
    sub.add_parser("answers")
    #delete file or one record
    p = sub.add_parser("delete")
    p.add_argument("doc_id")
    #change embedding model
    p = sub.add_parser("swap-model")
    p.add_argument("model")
    #clear db
    sub.add_parser("reset")
    return parser


def log_results(result: dict):
    for i, r in enumerate(result["results"], start=1):
        s = r["scores"]
        parts = [f"final={s['final']:.4f}"]
        if "bm25_rank" in s:
            parts.append(f"bm25 #{s['bm25_rank']} ({s['bm25_score']})")
        if "vector_rank" in s:
            parts.append(f"vector #{s['vector_rank']} ({s['vector_score']})")
        if "rerank" in s:
            parts.append(f"rerank {s['rerank']}")
        old = "  [superseded]" if r["superseded"] else ""
        LOGGER.info("%d. %s%s | %s | %s", i, r["doc_key"], old, r["title"], "  ".join(parts))
    LOGGER.info("model=%s code_query=%s top_similarity=%s low_confidence=%s %s ms", result["model"],
                result["code_query"], result["top_similarity"], result["low_confidence"], result["took_ms"])


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "serve":
            import uvicorn
            uvicorn.run("app.api:app", host="0.0.0.0", port=8000)
        elif args.command == "ingest":
            from app.ingest import ingest_folder
            show(ingest_folder(args.folder, args.deletions))
        elif args.command == "search":
            from app.search import search
            filters = dict(f.split("=", 1) for f in args.filter)
            log_results(search(args.query, args.mode, args.k, filters))
        elif args.command == "evaluate":
            from app.evaluate import run
            show(run(args.queries, args.modes.split(","), args.out))
            LOGGER.info("report written to %s", args.out)
        elif args.command == "answer":
            from app.rag import answer
            show(answer(args.question))
        elif args.command == "answers":
            from app.rag import answers_report
            LOGGER.info("answers written to %s", answers_report())
        elif args.command == "delete":
            from app.ingest import delete_document
            LOGGER.info("removed %d chunks of %s", delete_document(args.doc_id), args.doc_id)
        elif args.command == "swap-model":
            from app.swap import swap_model
            show(swap_model(args.model))
        elif args.command == "reset":
            from app.store import reset
            reset()
            LOGGER.info("all documents removed")
    except (ValueError, FileNotFoundError) as exc:      # bad input: short message, no traceback
        LOGGER.error("%s", exc)
        return 2
    except Exception as exc:                             # unexpected: message + full traceback
        LOGGER.error("command failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
