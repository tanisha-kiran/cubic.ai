"""
Chat-style frontend for the agentic pipeline, using Streamlit's native
chat components for a conversational UI with sidebar uploads, importable
source documents, and a voice-to-text helper.
"""

import json
import re
import time
from pathlib import Path
from uuid import uuid4

import streamlit as st
from agentic_graph import run_query
import qdrant_vault
from process_audio import normalize_audio_to_structured_content
from process_backend import normalize_pdf_to_structured_content

st.set_page_config(page_title="Sovereign AI", page_icon="🔒", layout="wide")


@st.cache_resource
def get_cached_vault():
    vault = qdrant_vault.SovereignVault()
    vault.index_structured_content("ocr_cache")
    return vault


qdrant_vault._vault_instance = get_cached_vault()


def _list_indexed_sources():
    items = []
    for cache_path in sorted(Path("ocr_cache").glob("*_structured.json"), reverse=True):
        try:
            with open(cache_path, "r", encoding="utf-8") as source:
                payload = json.load(source)
        except (OSError, json.JSONDecodeError):
            continue

        doc_id = payload.get("doc_id") or cache_path.stem.replace("_structured", "")
        filename = payload.get("filename") or payload.get("source_file") or cache_path.name
        modality = payload.get("modality", "document")
        items.append({
            "id": doc_id,
            "name": filename,
            "source": "indexed",
            "modality": modality,
            "filename": cache_path.name,
            "path": str(cache_path),
        })

    for folder_name in ["uploaded_pdfs", "uploaded_audio"]:
        folder = Path(folder_name)
        if not folder.exists():
            continue
        for file_path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not file_path.is_file():
                continue
            item_id = f"uploaded_{file_path.stem}_{uuid4().hex[:4]}"
            items.append({
                "id": item_id,
                "name": file_path.name,
                "source": "uploaded",
                "modality": "document" if folder_name == "uploaded_pdfs" else "audio",
                "path": str(file_path),
            })
    return items


def _delete_source(item):
    try:
        if Path(item["path"]).exists():
            Path(item["path"]).unlink()
        if item.get("filename") and Path("ocr_cache") / item["filename"] != Path(item["path"]):
            ignored_file = Path("ocr_cache") / item["filename"]
            if ignored_file.exists():
                ignored_file.unlink()
    except Exception:
        pass

    # Rebuild the sidebar index after deletion.
    current = st.session_state.get("indexed_sources", [])
    st.session_state.indexed_sources = [entry for entry in current if entry["id"] != item["id"]]


def _ingest_upload(uploaded_file, modality):
    source_dir = Path("uploaded_pdfs" if modality == "document" else "uploaded_audio")
    source_dir.mkdir(exist_ok=True)
    suffix = Path(uploaded_file.name).suffix.lower()
    doc_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(uploaded_file.name).stem).strip("_")
    doc_id = f"{doc_id or modality}_{uuid4().hex[:8]}"
    source_path = source_dir / f"{doc_id}{suffix}"
    source_path.write_bytes(uploaded_file.getvalue())

    if modality == "document":
        if suffix == ".pdf":
            structured_content = normalize_pdf_to_structured_content(str(source_path), doc_id)
        elif suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            structured_content = {
                "doc_id": doc_id,
                "filename": uploaded_file.name,
                "modality": "document",
                "pages": {
                    "page_1": {
                        "image_path": str(source_path),
                        "spatial_blocks": [{"text_lines": [uploaded_file.name]}],
                        "raw_text_stream": uploaded_file.name,
                    }
                },
            }
        else:
            text = source_path.read_text(encoding="utf-8", errors="replace")
            structured_content = {
                "doc_id": doc_id,
                "filename": uploaded_file.name,
                "modality": "document",
                "pages": {"page_1": {"spatial_blocks": [{"text_lines": [text]}], "raw_text_stream": text}},
            }
        with open(f"ocr_cache/{doc_id}_structured.json", "w", encoding="utf-8") as output:
            json.dump(structured_content, output, ensure_ascii=False, indent=2)
    else:
        structured_content = normalize_audio_to_structured_content(str(source_path), doc_id, filename=uploaded_file.name)

    if structured_content is None:
        raise RuntimeError(f"Could not process {uploaded_file.name}")

    qdrant_vault._get_vault_singleton().index_structured_content("ocr_cache")
    return doc_id


def _transcribe_voice_clip(audio_bytes, filename="voice_note.wav"):
    temp_dir = Path("uploaded_audio")
    temp_dir.mkdir(exist_ok=True)
    temp_path = temp_dir / f"voice_{uuid4().hex[:8]}_capture.wav"
    temp_path.write_bytes(audio_bytes)

    structured = normalize_audio_to_structured_content(str(temp_path), temp_path.stem, filename=filename)
    return (structured or {}).get("raw_text_stream", "").strip() if structured else ""


def _thinking_animation():
    phrases = [
        "Thinking...",
        "Processing...",
        "Reasoning...",
        "Checking evidence...",
        "Verifying...",
        "Finalizing...",
    ]
    status = st.status("Thinking...", state="running")
    for index in range(12):
        label = phrases[index % len(phrases)]
        status.update(label=label, state="running")
        time.sleep(0.35)
    return status


st.markdown(
    """
    <style>
        .stChatMessage { border-radius: 12px; padding: 6px 10px; }
        [data-testid="stChatMessageContent"] { font-size: 0.95rem; }
        .evidence-tag {
            display: inline-block; padding: 2px 10px; border-radius: 999px;
            font-size: 0.75rem; font-weight: 600; margin-right: 6px;
        }
        .tag-pass { background: #1a3d2e; color: #4ade80; }
        .tag-fail { background: #3d1a1a; color: #f87171; }
        .tag-fast { background: #1a2a3d; color: #60a5fa; }
        .tag-accurate { background: #3d2f1a; color: #fbbf24; }
        .upload-card { border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; padding: 8px 10px; margin-bottom: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_sources" not in st.session_state:
    st.session_state.indexed_sources = _list_indexed_sources()
if "active_document_id" not in st.session_state:
    st.session_state.active_document_id = None
if "draft_question" not in st.session_state:
    st.session_state.draft_question = ""

with st.sidebar:
    st.markdown("### 🔒 Sovereign AI")
    st.caption("Offline document and audio intelligence")
    st.divider()

    st.markdown("### Uploads")
    uploaded_files = st.file_uploader(
        "Add document or media",
        type=["pdf", "png", "jpg", "jpeg", "webp", "txt", "md", "csv", "wav", "mp3", "m4a", "ogg", "flac", "webm"],
        accept_multiple_files=True,
        help="Upload files to the local index. You can import any file into chat context afterwards.",
    )

    if uploaded_files:
        for uploaded in uploaded_files:
            file_type = "document" if Path(uploaded.name).suffix.lower() not in {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"} else "audio"
            try:
                with st.spinner(f"Indexing {uploaded.name}..."):
                    _ingest_upload(uploaded, file_type)
                st.success(f"Added {uploaded.name}")
            except Exception as exc:
                st.error(f"Could not add {uploaded.name}: {exc}")

        st.session_state.indexed_sources = _list_indexed_sources()
        st.rerun()

    st.divider()
    st.markdown("### Available documents")
    sources = st.session_state.indexed_sources
    if not sources:
        st.caption("No indexed documents yet.")
    else:
        for item in sources:
            with st.container():
                st.markdown(f"<div class='upload-card'>{item['name']}</div>", unsafe_allow_html=True)
                col_use, col_del = st.columns([1, 1])
                with col_use:
                    if st.button("Import", key=f"use_{item['id']}", use_container_width=True):
                        st.session_state.active_document_id = item["id"]
                        st.session_state.draft_question = f"Discuss the document {item['name']}"
                        st.success(f"Imported {item['name']} into the chat context.")
                with col_del:
                    if st.button("Delete", key=f"del_{item['id']}", use_container_width=True):
                        _delete_source(item)
                        st.session_state.indexed_sources = _list_indexed_sources()
                        st.rerun()

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("Sovereign Document & Audio Intelligence")
st.caption("Ask about your indexed documents or audio — runs entirely offline")

if st.session_state.get("active_document_id"):
    current_doc = next((x for x in st.session_state.indexed_sources if x["id"] == st.session_state.active_document_id), None)
    if current_doc:
        st.info(f"Active document in chat: {current_doc['name']}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🔒"):
        st.write(msg["content"])
        if msg["role"] == "assistant" and "result" in msg:
            result = msg["result"]
            tags = ""
            tags += '<span class="evidence-tag tag-pass">VERIFIED</span>' if result["verified"] else '<span class="evidence-tag tag-fail">LOW CONFIDENCE</span>'
            if result.get("model_used"):
                tier = "fast" if "3b" in result["model_used"].lower() else "accurate"
                tags += f'<span class="evidence-tag tag-{tier}">{result["model_used"]}</span>'
            st.markdown(tags, unsafe_allow_html=True)

            with st.expander("Reasoning trace & evidence"):
                c1, c2 = st.columns(2)
                with c1:
                    st.metric("Confidence", f"{result['confidence']:.3f}" if result["confidence"] is not None else "n/a")
                    st.metric("Retries", f"{result['retry_count']}/2")
                    if result.get("image_path"):
                        st.caption("Source image:")
                        try:
                            st.image(result["image_path"], width=250)
                        except Exception:
                            pass
                with c2:
                    for line in result["trace"]:
                        st.caption(f"• {line}")

with st.form("chat_form", clear_on_submit=True):
    c1, c2 = st.columns([5, 1])
    with c1:
        user_input = st.text_input(
            "Ask a question",
            key="chat_text",
            value=st.session_state.draft_question,
            placeholder="Ask about your uploaded document or recording...",
        )
    with c2:
        st.caption("Voice")
        recorded = st.audio_input("🎙️ Dictate", key="voice_input")
        if recorded is not None:
            transcribed = _transcribe_voice_clip(recorded.getvalue(), recorded.name)
            if transcribed:
                st.session_state.draft_question = transcribed
                st.session_state.chat_text = transcribed
                st.success("Voice converted to text.")

    submitted = st.form_submit_button("Send", use_container_width=True)

if submitted and user_input.strip():
    question = user_input.strip()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.write(question)

    with st.chat_message("assistant", avatar="🔒"):
        status = _thinking_animation()
        try:
            result = run_query(question)
            answer = result["final_answer"]
            status.update(label="Response ready.", state="complete")
        except Exception as exc:
            answer = f"Error running pipeline: {exc}"
            result = None
            status.update(label="Pipeline error.", state="error")

        st.write(answer)

        if result:
            tags = ""
            tags += '<span class="evidence-tag tag-pass">VERIFIED</span>' if result["verified"] else '<span class="evidence-tag tag-fail">LOW CONFIDENCE</span>'
            st.markdown(tags, unsafe_allow_html=True)
            with st.expander("Reasoning trace & evidence"):
                for line in result["trace"]:
                    st.caption(f"• {line}")

    st.session_state.messages.append({"role": "assistant", "content": answer, **({"result": result} if result else {})})
    st.session_state.draft_question = ""
    st.rerun()