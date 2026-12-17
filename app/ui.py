"""Small Streamlit page with score breakdown. It only calls the API (http://app:8000 inside Docker)."""
import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8100")

st.set_page_config(page_title="Northgate search (LangChain)", layout="wide")
st.title("Northgate Freight search - LangChain version")

query = st.text_input("Question or code", placeholder="E-4012, NG-220-B, how many days of annual leave ...")
col1, col2, col3 = st.columns([2, 1, 1])
mode = col1.radio("Mode", ["hybrid", "bm25", "vector", "weighted", "rerank"], horizontal=True)
department = col2.selectbox("Department", ["", "Engineering", "HR", "Finance", "Security", "Support", "Product", "Catalog"])
doc_type = col3.selectbox("Doc type", ["", "postmortem", "policy", "runbook", "manual", "faq", "ticket", "product"])
filters = {key: value for key, value in (("department", department), ("doc_type", doc_type)) if value}

search_clicked, answer_clicked = st.columns(2)
if search_clicked.button("Search", use_container_width=True) and query:
    data = httpx.get(f"{API_URL}/search", params={"q": query, "mode": mode, "k": 10, **filters}, timeout=120).json()
    if data["low_confidence"]:
        st.warning(f"Low confidence (best similarity {data['top_similarity']}). The answer may not be in the documents.")
    st.caption(f"{len(data['results'])} results in {data['took_ms']} ms  |  model {data['model']}  |  "
               f"code query: {data['code_query']}")
    st.dataframe([{"#": i, "document": r["doc_key"], "final": r["scores"]["final"],
                   "bm25 rank": r["scores"].get("bm25_rank"), "bm25 score": r["scores"].get("bm25_score"),
                   "vector rank": r["scores"].get("vector_rank"), "similarity": r["scores"].get("vector_score"),
                   "rerank": r["scores"].get("rerank"), "superseded": r["superseded"]}
                  for i, r in enumerate(data["results"], start=1)], hide_index=True)
    for i, r in enumerate(data["results"], start=1):
        with st.expander(f"{i}. {r['title']}  -  {r['doc_key']}"):
            st.text(r["content"])

if answer_clicked.button("Answer with LLM", use_container_width=True) and query:
    with st.spinner("Asking the LLM ..."):
        response = httpx.post(f"{API_URL}/answer", json={"question": query, **filters}, timeout=300)
    if response.status_code != 200:
        st.error(response.json().get("detail"))
    else:
        data = response.json()
        st.markdown(data["answer"])
        for s in data["sources"]:
            st.caption(f"[{s['n']}] {s['title']} - {s['doc_key']}  (chunk {s['chunk_id']})")
