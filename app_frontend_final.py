"""
FINAL demo frontend for the real agentic pipeline (Router -> Qdrant Retriever
-> Reasoner [Ollama qwen2.5vl:3b] -> Verifier -> Summarizer), covering both
document and audio-sourced questions.

Run: streamlit run app_frontend_final.py
Requires: agentic_graph.py, qdrant_vault.py in the same folder, ocr_cache/
populated (documents + audio), and `ollama serve` running with
qwen2.5vl:3b pulled.
"""

import streamlit as st
from agentic_graph import run_query
import qdrant_vault

st.set_page_config(page_title="Sovereign Document & Audio Intelligence", layout="wide")

# FIX for "Cannot send a request, as the client has been closed" -- Streamlit
# re-runs this whole script on every interaction. A plain module-level
# singleton (qdrant_vault._vault_instance) doesn't survive that safely --
# its internal httpx client gets closed between reruns. st.cache_resource
# is Streamlit's proper mechanism for exactly this: an expensive resource
# (embedding model + Qdrant client) that should be created ONCE and reused
# safely across every rerun in this session.
@st.cache_resource
def get_cached_vault():
    vault = qdrant_vault.SovereignVault()
    vault.index_structured_content("ocr_cache")
    return vault


# Hand the safely-cached instance to agentic_graph's singleton getter, so
# retriever_node's internal get_vault_singleton() call returns THIS instance
# instead of creating a fresh (or reusing a broken) one.
qdrant_vault._vault_instance = get_cached_vault()

st.title("Sovereign Agentic Reasoning Pipeline")
st.caption(
    "Router → Qdrant Retriever → Reasoner (qwen2.5vl:3b via Ollama) → "
    "Verifier → Summarizer — fully offline, documents and audio both supported"
)

with st.sidebar:
    st.header("About this demo")
    st.markdown(
        "- **Documents**: questions answered using retrieved text + the "
        "actual page image, sent to a local vision-language model\n"
        "- **Audio**: questions answered from local Whisper transcripts "
        "(text-only, no image — correct behavior, not a limitation)\n"
        "- **Verifier**: retries up to 2x on low confidence before giving "
        "up gracefully\n\n"
        "Model: pretrained qwen2.5vl:3b (QLoRA fine-tuning validated on a "
        "subset, full-scale training in progress)"
    )

question = st.text_input(
    "Ask a question",
    value="What is the total balance due?"
)

st.caption(
    "Try a document question ('What is the total balance due?'), "
    "an audio question ('What was said in the recording?'), "
    "a paraphrase ('How much money is owed?'), "
    "or an unanswerable one ('What is the CEO's phone number?')"
)

if st.button("Run Pipeline", type="primary"):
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

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Confidence", f"{result['confidence']:.3f}" if result["confidence"] is not None else "n/a")
            st.metric("Modality", result["modality"])
        with m2:
            st.metric("Verifier", "PASS" if result["verified"] else "FAIL")
            st.metric("Retries", f"{result['retry_count']} / 2")

        if result.get("image_path"):
            st.subheader("Source Image (what the model actually saw)")
            try:
                st.image(result["image_path"], width=350)
            except Exception:
                st.caption(f"(image path recorded but not displayable here: {result['image_path']})")
        else:
            st.caption("No image used for this answer (audio-sourced or no match found)")

    with col2:
        st.subheader("Reasoning Trace")
        for i, line in enumerate(result["trace"]):
            if "PASS" in line:
                st.success(f"{i+1}. {line}")
            elif "FAIL" in line or "no results" in line or "ERROR" in line:
                st.warning(f"{i+1}. {line}")
            else:
                st.info(f"{i+1}. {line}")

    with st.expander("Retrieved context (raw text from Qdrant)"):
        st.text(result["retrieved_context"] or "(none)")

st.divider()
st.caption("Runs entirely locally: Qdrant embedded, Ollama local inference, no cloud calls.")
