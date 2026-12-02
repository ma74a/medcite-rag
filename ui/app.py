"""Streamlit UI for MedCite.

Run from the project root:

    streamlit run ui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import config  # noqa: E402
from ui.service import RAGService  # noqa: E402


st.set_page_config(
    page_title="MedCite · Medical RAG",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_service() -> RAGService:
    return RAGService()


def render_answer(result: dict[str, Any]) -> None:
    """Render one RAG response, including citations and passages."""

    if result.get("error"):
        st.error(result["error"])
        return

    if result.get("refused"):
        st.warning(result.get("answer", "Insufficient evidence."))
    else:
        st.markdown(result.get("answer", ""))

    timings = result.get("timings") or {}
    st.caption(
        f"Retrieval: `{result.get('retrieval')}` · "
        f"top-{result.get('top_k')} · "
        f"retrieval {timings.get('retrieval_s', '?')}s · "
        f"generation {timings.get('generation_s', '?')}s"
    )

    citations = result.get("citations") or []

    if citations:
        sources = sorted({citation["source"] for citation in citations})
        st.markdown(
            "**Sources:** " + " · ".join(f"`{source}`" for source in sources)
        )

    chunks = result.get("chunks") or []

    if chunks:
        with st.expander(f"Retrieved passages ({len(chunks)})"):
            for index, chunk in enumerate(chunks, start=1):
                score = chunk.get("score")
                score_text = (
                    f" · score {score:.4f}"
                    if isinstance(score, (int, float))
                    else ""
                )
                st.markdown(
                    f"**{index}. {chunk.get('source', 'unknown')} · "
                    f"chunk {chunk.get('chunk_index', '?')}{score_text}**"
                )
                st.write(chunk.get("text", ""))
                st.divider()


def main() -> None:
    service = get_service()

    try:
        status = service.status()
    except Exception as error:  # noqa: BLE001 - show setup errors in the UI
        st.error(f"Could not read the indexes: {type(error).__name__}: {error}")
        status = {
            "model": config.LLM_MODEL,
            "default_top_k": config.TOP_K,
            "index": {
                "faiss_vectors": 0,
                "bm25_chunks": 0,
                "faiss_partial": False,
                "faiss_ready": False,
            },
        }

    index = status.get("index") or {}

    with st.sidebar:
        st.title("🩺 MedCite")
        st.caption("Grounded answers from medical textbooks")
        st.divider()

        faiss_count = index.get("faiss_vectors", 0)
        bm25_count = index.get("bm25_chunks", 0)

        first, second = st.columns(2)
        first.metric("FAISS", f"{faiss_count:,}")
        second.metric("BM25", f"{bm25_count:,}")

        if index.get("faiss_partial"):
            st.warning(
                f"FAISS is still building ({faiss_count:,}/{bm25_count:,}). "
                "Hybrid and semantic retrieval use a partial index."
            )
        elif not index.get("faiss_ready"):
            st.info("No FAISS index yet. BM25 retrieval is available.")

        st.caption(f"Model: `{status.get('model')}`")
        st.divider()

        retrieval = st.selectbox(
            "Retrieval",
            options=["hybrid", "bm25", "semantic"],
            help=(
                "Hybrid fuses BM25 and semantic results with RRF. "
                "BM25 works without the FAISS index."
            ),
        )
        top_k = st.slider(
            "Passages (top-k)",
            min_value=1,
            max_value=12,
            value=int(status.get("default_top_k", 4)),
        )

        st.divider()

        if st.button("Reload index", width="stretch"):
            service.reload_index()
            st.success("Index cache cleared. It will reload on the next query.")
            st.rerun()

        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    st.subheader("Ask a clinical question")
    st.caption(
        "MedCite answers only from retrieved textbook passages. "
        "If the evidence is insufficient, it refuses instead of guessing."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                render_answer(message["result"])

    prompt = st.chat_input("e.g. What is the first-line treatment for ...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and generating an answer…"):
                try:
                    result = service.ask(
                        prompt,
                        retrieval=retrieval,
                        top_k=top_k,
                    )
                except Exception as error:  # noqa: BLE001
                    result = {"error": f"{type(error).__name__}: {error}"}

            render_answer(result)

        st.session_state.messages.append(
            {"role": "assistant", "result": result}
        )


if __name__ == "__main__":
    main()
