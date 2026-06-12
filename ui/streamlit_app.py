import os
import uuid
import tempfile
import streamlit as st

import app.engine as engine
from app.ingest import ingest_pdf


def init_session():
    for k, v in [
        ("session_id", str(uuid.uuid4())),
        ("messages", []),
        ("indexed_docs", []),
        ("citations_store", {}),
    ]:
        st.session_state.setdefault(k, v)


def fetch_health():
    if not engine.rag_engine:
        return None
    docs = engine.rag_engine.get_indexed_docs(st.session_state.session_id)
    count = engine.rag_engine.get_chunk_count(st.session_state.session_id)
    st.session_state.indexed_docs = docs
    return {"model_ready": engine.model_ready.is_set(), "chunks_indexed": count, "docs_ingested": docs}


def upload_pdfs(files):
    results = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name
        try:
            result = ingest_pdf(tmp_path, f.name, engine.collection, engine.embedder, st.session_state.session_id)
            results.append(result)
        except ValueError as e:
            st.error(f"❌ {f.name}: {e}")
        finally:
            os.unlink(tmp_path)
    if results:
        total = {
            "filename": ", ".join(r["filename"] for r in results),
            "pages": sum(r["pages"] for r in results),
            "chunks": sum(r["chunks"] for r in results),
            "time_taken": round(sum(r["time_taken"] for r in results), 2),
        }
        st.success(f"✅ Indexed {total['filename']}: {total['pages']} pages, {total['chunks']} chunks in {total['time_taken']}s")
        fetch_health()


def send_message(question):
    if not engine.rag_engine:
        return None
    return engine.rag_engine.answer(question, st.session_state.session_id)


def main():
    st.set_page_config(page_title="DocChat", page_icon="📄", layout="wide")
    st.markdown("""
    <style>
        .main > div { padding-bottom: 2rem; }
        .stApp header { background-color: transparent; }
        .citation-block {
            background: #f0f2f6; border-radius: 8px; padding: 12px;
            margin: 8px 0; border-left: 4px solid #4CAF50;
        }
        .refusal {
            background: #fff3e0; border-left: 4px solid #ff9800;
            padding: 12px; border-radius: 8px;
        }
    </style>
    """, unsafe_allow_html=True)

    init_session()

    if not st.session_state.get("backend_ready"):
        health = fetch_health()
        if health and health.get("model_ready"):
            st.session_state.backend_ready = True

    if not st.session_state.get("backend_ready"):
        st.info("⏳ Starting backend (model loading, ~10s)...")

    with st.sidebar:
        st.title("📄 DocChat")
        st.caption("Chat with your PDFs")
        st.divider()
        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose PDF files", type="pdf", accept_multiple_files=True, label_visibility="collapsed",
        )
        if uploaded_files:
            upload_pdfs(uploaded_files)
        st.divider()
        st.subheader("Indexed Documents")
        if st.session_state.indexed_docs:
            for doc in st.session_state.indexed_docs:
                st.markdown(f"- 📘 {doc}")
        else:
            st.caption("No documents indexed yet.")
        if st.button("🗑️ Clear My Documents", type="secondary", use_container_width=True):
            engine.rag_engine.reset_collection(st.session_state.session_id)
            st.session_state.indexed_docs = []
            st.session_state.messages = []
            st.session_state.citations_store = {}
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()
        st.divider()
        if st.session_state.get("backend_ready"):
            health = fetch_health()
            if health:
                st.metric("Chunks Indexed", health.get("chunks_indexed", 0))

    st.title("💬 Chat with Your Documents")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            msg_id = id(msg)
            if msg["role"] == "assistant" and msg_id in st.session_state.citations_store:
                with st.expander("📚 Sources"):
                    for c in st.session_state.citations_store[msg_id]:
                        st.markdown(
                            f'<div class="citation-block">'
                            f'<strong>{c["filename"]}</strong> — Page {c["page"]}<br>'
                            f'<code>{c["chunk_id"]}</code><br>'
                            f'<em>"{c["snippet"][:200]}..."</em></div>',
                            unsafe_allow_html=True,
                        )

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                result = send_message(prompt)
            if result:
                answer = result["answer"]
                citations = result.get("citations", [])
                if "can't find this" in answer.lower():
                    st.markdown(f'<div class="refusal">{answer}</div>', unsafe_allow_html=True)
                elif "unavailable" in answer.lower() or "rate limit" in answer.lower():
                    st.warning(answer)
                else:
                    st.markdown(answer)
                msg_entry = {"role": "assistant", "content": answer}
                st.session_state.messages.append(msg_entry)
                msg_id = id(msg_entry)
                st.session_state.citations_store[msg_id] = citations
                if citations:
                    with st.expander("📚 Sources", expanded=True):
                        for c in citations:
                            st.markdown(
                                f'<div class="citation-block">'
                                f'<strong>{c["filename"]}</strong> — Page {c["page"]}<br>'
                                f'<code>{c["chunk_id"]}</code><br>'
                                f'<em>"{c["snippet"][:200]}..."</em></div>',
                                unsafe_allow_html=True,
                            )
            else:
                st.error("Failed to get response from backend")
