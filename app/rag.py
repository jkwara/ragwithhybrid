"""Answer a question with an LLM (Ollama), using only the search results as sources."""
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app import config
from app.search import search

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You answer questions for Northgate Freight staff. Use ONLY the numbered sources. "
               "Cite the sources you use like [1]. If the sources do not contain the answer, "
               "say \"I don't know based on the documents.\""),
    ("human", "Sources:\n{sources}\n\nQuestion: {question}"),
])

DECLINE = "I could not find this in the documents."


def answer(question: str, filters: dict | None = None, k: int = 5) -> dict:
    found = search(question, mode="hybrid", k=k, filters=filters)
    if found["low_confidence"] or not found["results"]:      # nothing relevant -> do NOT call the LLM
        return {"question": question, "answer": DECLINE, "sources": [],
                "low_confidence": True, "top_similarity": found["top_similarity"]}

    sources = "\n\n".join(f"[{i}] {r['title']} ({r['doc_key']})\n{r['content']}"
                          for i, r in enumerate(found["results"], start=1))
    chain = PROMPT | ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_URL, temperature=0) | StrOutputParser()
    try:
        text = chain.invoke({"sources": sources, "question": question})
    except Exception as exc:
        raise RuntimeError(f"LLM not reachable at {config.OLLAMA_URL} ({exc}). Run: make llm") from exc
    return {"question": question, "answer": text, "low_confidence": False,
            "top_similarity": found["top_similarity"],
            "sources": [{"n": i, "doc_key": r["doc_key"], "chunk_id": r["chunk_id"], "title": r["title"]}
                        for i, r in enumerate(found["results"], start=1)]}


SAMPLE_QUESTIONS = [
    "How many days of annual leave do I get?",
    "What does error E-4012 on the scanner mean and how do I fix it?",
    "How many API requests per minute does the Business plan allow?",
    "What caused the tracking outage in March 2025?",
    "What is the hotel limit per night for business travel?",
    "Is gym membership reimbursed?",                          # not in the documents -> must decline
]


def answers_report(out_path: str = "reports/answers.md") -> str:
    """Bonus evidence: answers with citations for 5 questions + 1 that must be declined."""
    lines = ["# LLM answers (hybrid search top 5 -> " + config.LLM_MODEL + ")", ""]
    for q in SAMPLE_QUESTIONS:
        a = answer(q)
        lines += [f"## {q}", "", a["answer"], ""]
        lines += [f"- [{s['n']}] {s['doc_key']} (chunk `{s['chunk_id']}`)" for s in a["sources"]]
        lines += ["", f"top similarity {a['top_similarity']}, low confidence {a['low_confidence']}", ""]
    Path(out_path).write_text("\n".join(lines))
    return out_path
