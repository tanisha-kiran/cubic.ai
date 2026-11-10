"""
Demo frontend for the agentic LangGraph pipeline (Router -> Retriever ->
Reasoner -> Verifier -> Summarizer), including real Qdrant retrieval.

This is separate from the older app_frontend.py (which talks to the simpler
keyword-matching app_backend.py). This one visualizes your CURRENT strongest
working piece -- the actual agentic graph -- which is what's worth showing
in a review.

Run: streamlit run app_frontend_graph.py
Requires: agentic_graph.py and qdrant_vault.py in the same folder, and
ocr_cache/ already populated (run qdrant_vault.py once first to index it).
"""

import streamlit as st
from agentic_graph import run_query

st.set_page_config(page_title="Agentic Reasoning Pipeline", layout="wide")

st.title("Sovereign Agentic Reasoning Pipeline")
st.caption("Router → Qdrant Retriever → Reasoner → Verifier → Summarizer, running fully offline")

question = st.text_input(
    "Ask a question about your indexed documents/audio",
    value="What is the total balance due?"
)

col_run, col_examples = st.columns([1, 3])
with col_run:
    run_clicked = st.button("Run Pipeline", type="primary")
with col_examples:
    st.caption("Try: 'How much money is owed?' (paraphrase test) or 'What is the CEO's phone number?' (unanswerable test)")

if run_clicked:
    with st.spinner("Running the agentic graph..."):
        try:
            result = run_query(question)
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Final Answer")
        if result["verified"]:
            st.success(result["final_answer"])
        else:
            st.warning(result["final_answer"])

        st.metric("Confidence", f"{result['confidence']:.3f}" if result["confidence"] is not None else "n/a")
        st.metric("Verifier Result", "PASS" if result["verified"] else "FAIL (gave up after retries)")
        st.metric("Retries Used", f"{result['retry_count']} / 2")
        st.metric("Modality Detected", result["modality"])

    with col2:
        st.subheader("Reasoning Trace (live, not scripted)")
        for i, line in enumerate(result["trace"]):
            if "PASS" in line:
                st.success(f"{i+1}. {line}")
            elif "FAIL" in line or "no results" in line:
                st.warning(f"{i+1}. {line}")
            else:
                st.info(f"{i+1}. {line}")

    with st.expander("Retrieved context (what the Retriever pulled from Qdrant)"):
        st.text(result["retrieved_context"] or "(none)")

st.divider()
st.caption(
    "This pipeline runs entirely locally: Qdrant in embedded mode, "
    "sentence-transformer embeddings on CPU, no cloud calls at inference time."
)
