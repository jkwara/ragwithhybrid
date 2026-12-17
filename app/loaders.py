"""Read one file -> a list of LangChain Documents with metadata.

7 formats: .md .txt .html .pdf .docx (text) and .csv .jsonl (records).
LangChain loaders do the reading; this file only adds the metadata we filter on.
"""
import csv
import json
import re
from pathlib import Path

import yaml
from langchain_community.document_loaders import BSHTMLLoader, Docx2txtLoader, PyMuPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

SUPPORTED = {".md", ".txt", ".html", ".htm", ".pdf", ".docx", ".csv", ".jsonl"}
FOLDER_DEPARTMENT = {"hr": "HR"}            # other folders: engineering -> Engineering
TITLE_WORDS = ["postmortem", "runbook", "policy", "manual", "faq", "guide"]   # title word -> doc_type


def date_number(value) -> int:
    """'2025-03-11' or '2025-03-11T09:20:00Z' -> 20250311.  0 = no date.  A number is easy to filter (>=)."""
    found = re.search(r"(\d{4})-(\d{2})-(\d{2})", str(value or ""))
    return int("".join(found.groups())) if found else 0


def doc_type_from_title(title: str) -> str:
    title = title.lower()
    return next((word for word in TITLE_WORDS if word in title), "document")


def load_file(path: Path, root: Path) -> list[Document]:
    """Main entry: pick the loader by file extension."""
    source = path.relative_to(root).as_posix()              # e.g. "hr/leave_policy_2025.md"
    folder = source.split("/")[0] if "/" in source else ""
    base = {                                                # metadata every chunk gets
        "source": source, "doc_key": source, "title": path.stem.replace("_", " "),
        "department": FOLDER_DEPARTMENT.get(folder, folder.title()),
        "doc_type": "document", "status": "current", "date_num": 0,
    }
    ext = path.suffix.lower()
    if ext == ".md":
        docs = load_markdown(path, base)
    elif ext == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            docs = records_to_documents(list(csv.DictReader(f)), base, "product")
    elif ext == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        docs = records_to_documents(rows, base, "ticket")
    elif ext == ".pdf":
        docs = load_with(PyMuPDFLoader(str(path)), base)
        if not any(d.page_content.strip() for d in docs):   # scanned PDF (only an image) -> OCR the image
            docs = load_with(PyMuPDFLoader(str(path), extract_images=True), base)   # uses RapidOCR
            for d in docs:
                d.metadata["ocr"] = True
    elif ext in (".html", ".htm"):
        docs = load_with(BSHTMLLoader(str(path), open_encoding="utf-8"), base)
    elif ext == ".docx":
        docs = load_with(Docx2txtLoader(str(path)), base)
    else:                                                   # .txt
        docs = load_text(path, base)

    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise ValueError("no text found (empty or unreadable file)")
    return docs


def load_with(loader, base: dict) -> list[Document]:
    """Generic LangChain loader (PDF gives one Document per page)."""
    docs = []
    for d in loader.load():
        meta = dict(base)
        first_line = d.page_content.strip().split("\n")[0][:120]
        meta["title"] = d.metadata.get("title") or first_line or base["title"]
        if "page" in d.metadata:
            meta["page"] = d.metadata["page"] + 1             # LangChain counts pages from 0
        meta["doc_type"] = doc_type_from_title(meta["title"])
        docs.append(Document(page_content=d.page_content, metadata=meta))
    title = docs[0].metadata["title"] if docs else base["title"]
    for d in docs:                                          # all pages share the first page's title
        d.metadata["title"] = title
        d.metadata["doc_type"] = doc_type_from_title(title)
    return docs


def load_text(path: Path, base: dict) -> list[Document]:
    """Plain text. First line = title; 'Version: 2.4' and 'Effective: 2025-02-01' are read if present."""
    text = TextLoader(str(path), encoding="utf-8").load()[0].page_content
    meta = dict(base)
    meta["title"] = text.strip().split("\n")[0].strip() or base["title"]
    meta["doc_type"] = doc_type_from_title(meta["title"])
    version = re.search(r"Version:\s*(\S+)", text)
    if version:
        meta["version"] = version.group(1)
    effective = re.search(r"Effective:\s*(\S+)", text)
    if effective:
        meta["date_num"] = date_number(effective.group(1))
    return [Document(page_content=text, metadata=meta)]


def load_markdown(path: Path, base: dict) -> list[Document]:
    """Markdown: read the YAML front matter, then cut the body at the # / ## / ### headings."""
    text = path.read_text(encoding="utf-8")
    front = {}
    if text.startswith("---"):
        _, front_text, text = text.split("---", 2)
        front = yaml.safe_load(front_text) or {}

    meta = dict(base)
    for key in ("title", "department", "doc_type", "status", "version", "doc_id"):
        if front.get(key):
            meta[key] = str(front[key])
    meta["doc_type"] = meta["doc_type"].lower() if front.get("doc_type") else doc_type_from_title(meta["title"])
    meta["date_num"] = date_number(front.get("effective_date") or front.get("incident_date"))

    splitter = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False)
    docs = []
    for part in splitter.split_text(text):
        section = part.metadata.get("h3") or part.metadata.get("h2") or part.metadata.get("h1") or ""
        docs.append(Document(page_content=part.page_content, metadata={**meta, "section": section}))
    return docs


def records_to_documents(rows: list[dict], base: dict, doc_type: str) -> list[Document]:
    """CSV row / JSONL line -> one Document. doc_key = 'file#id' (first column = id)."""
    docs = []
    for row in rows:
        record_id = str(next(iter(row.values())))
        meta = {**base, "doc_key": f"{base['source']}#{record_id}", "doc_type": doc_type,
                "title": str(row.get("name") or row.get("subject") or record_id),
                "date_num": date_number(row.get("updated_at") or row.get("created_at"))}
        for key, value in row.items():                       # short fields become filters (priority, warehouse ...)
            if isinstance(value, (str, int, float, bool)) and len(str(value)) <= 60:
                meta["ticket_status" if key == "status" else key] = value   # keep "status" for current/superseded
        content = "\n".join(f"{key}: {value}" for key, value in row.items())
        docs.append(Document(page_content=content, metadata=meta))
    return docs
