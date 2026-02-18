"""
Streamlit front-end for the RAG Production App.

Features
--------
- Clean Black & White theme with toggle
- Sidebar navigation: Upload, Ask, Documents
- Multi-file upload (PDF, TXT, DOCX)
- Chat-style Q&A with session history
- Document management (list / delete)
- Export conversation as text file
"""

import asyncio
import time
from pathlib import Path

import inngest
import requests
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Production App",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme CSS ───────────────────────────────────────────────────────────
DARK_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        background-color: #0a0a0a !important;
        color: #e5e5e5 !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #111111 !important;
        border-right: 1px solid #222222;
    }
    section[data-testid="stSidebar"] * {
        color: #d4d4d4 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    /* ALL text and headings */
    h1, h2, h3, h4, h5, h6,
    p, span, label, div {
        color: #e5e5e5 !important;
        -webkit-text-fill-color: #e5e5e5 !important;
    }

    /* Page headings */
    .main h1 {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
        border-bottom: 2px solid #333333;
        padding-bottom: 0.5rem;
    }
    .main h2, .main h3 {
        color: #f0f0f0 !important;
        -webkit-text-fill-color: #f0f0f0 !important;
        font-weight: 600 !important;
    }

    /* Cards */
    .info-card {
        background-color: #161616;
        border: 1px solid #2a2a2a;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .info-card:hover {
        border-color: #444444;
    }

    /* Inputs */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stTextArea textarea {
        background-color: #1a1a1a !important;
        border: 1px solid #333333 !important;
        border-radius: 8px !important;
        color: #e5e5e5 !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stTextInput > div > div > input:focus,
    .stTextArea textarea:focus {
        border-color: #555555 !important;
        box-shadow: 0 0 0 1px #555555 !important;
    }

    /* Buttons — all types */
    .stButton > button,
    .stFormSubmitButton > button,
    .stDownloadButton > button {
        background-color: #ffffff !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.2rem !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button *,
    .stFormSubmitButton > button *,
    .stDownloadButton > button * {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #e0e0e0 !important;
        transform: translateY(-1px) !important;
    }

    /* Sidebar buttons — slightly different style */
    section[data-testid="stSidebar"] .stButton > button {
        background-color: #222222 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 1px solid #333333 !important;
    }
    section[data-testid="stSidebar"] .stButton > button * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #333333 !important;
        border-color: #555555 !important;
    }

    /* Toggle */
    .stToggle label span {
        color: #d4d4d4 !important;
        -webkit-text-fill-color: #d4d4d4 !important;
    }

    /* Select / number input labels */
    .stSelectbox label, .stNumberInput label,
    .stTextInput label, .stFileUploader label,
    .stTextArea label {
        color: #cccccc !important;
        -webkit-text-fill-color: #cccccc !important;
    }

    /* Chat input */
    [data-testid="stChatInput"] textarea {
        background-color: #141414 !important;
        border: 1px solid #333333 !important;
        color: #e5e5e5 !important;
        -webkit-text-fill-color: #e5e5e5 !important;
    }
    [data-testid="stChatInput"] button {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    /* File uploader inner text */
    .stFileUploader small, .stFileUploader span {
        color: #999999 !important;
        -webkit-text-fill-color: #999999 !important;
    }

    /* Caption text */
    .stCaption, [data-testid="stCaption"] {
        color: #888888 !important;
        -webkit-text-fill-color: #888888 !important;
    }

    /* File uploader */
    .stFileUploader > div {
        background-color: #141414 !important;
        border: 2px dashed #333333 !important;
        border-radius: 10px !important;
    }
    .stFileUploader > div:hover {
        border-color: #555555 !important;
    }

    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 2rem !important;
    }
    [data-testid="stMetricLabel"] {
        color: #999999 !important;
        -webkit-text-fill-color: #999999 !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: #141414 !important;
        border: 1px solid #222222 !important;
        border-radius: 10px !important;
        padding: 1rem !important;
        margin-bottom: 0.5rem;
    }

    /* Dividers */
    hr {
        border-color: #222222 !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab"] {
        color: #999999 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #ffffff !important;
        border-bottom-color: #ffffff !important;
    }

    /* Alerts / success / error / info / warning */
    .stAlert > div {
        color: #e5e5e5 !important;
    }
    .stAlert > div * {
        color: #e5e5e5 !important;
        -webkit-text-fill-color: #e5e5e5 !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0a0a0a; }
    ::-webkit-scrollbar-thumb {
        background: #333333;
        border-radius: 3px;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 50px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .badge-online {
        background-color: #1a3a1a;
        color: #4ade80;
        border: 1px solid #2d5a2d;
    }
    .badge-offline {
        background-color: #3a1a1a;
        color: #f87171;
        border: 1px solid #5a2d2d;
    }

    /* Source tag */
    .source-tag {
        display: inline-block;
        padding: 0.15rem 0.5rem;
        background-color: #1a1a1a;
        border: 1px solid #333333;
        border-radius: 6px;
        font-size: 0.8rem;
        color: #d4d4d4 !important;
        -webkit-text-fill-color: #d4d4d4 !important;
        margin: 0.1rem;
    }

    /* Doc card */
    .doc-card {
        background-color: #161616;
        border: 1px solid #2a2a2a;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
    }
</style>
"""

LIGHT_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        background-color: #ffffff !important;
        color: #111111 !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #f7f7f7 !important;
        border-right: 1px solid #e5e5e5;
    }
    section[data-testid="stSidebar"] * {
        color: #333333 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    /* ALL text and headings */
    h1, h2, h3, h4, h5, h6,
    p, span, label, div {
        color: #111111 !important;
        -webkit-text-fill-color: #111111 !important;
    }

    /* Page headings */
    .main h1 {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        font-weight: 700 !important;
        border-bottom: 2px solid #e5e5e5;
        padding-bottom: 0.5rem;
    }
    .main h2, .main h3 {
        color: #1a1a1a !important;
        -webkit-text-fill-color: #1a1a1a !important;
        font-weight: 600 !important;
    }

    /* Cards */
    .info-card {
        background-color: #fafafa;
        border: 1px solid #e5e5e5;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .info-card:hover {
        border-color: #cccccc;
    }

    /* Inputs */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stTextArea textarea {
        background-color: #ffffff !important;
        border: 1px solid #d4d4d4 !important;
        border-radius: 8px !important;
        color: #111111 !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stTextInput > div > div > input:focus,
    .stTextArea textarea:focus {
        border-color: #999999 !important;
        box-shadow: 0 0 0 1px #999999 !important;
    }

    /* Buttons — all types */
    .stButton > button,
    .stFormSubmitButton > button,
    .stDownloadButton > button {
        background-color: #111111 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.2rem !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button *,
    .stFormSubmitButton > button *,
    .stDownloadButton > button * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #333333 !important;
        transform: translateY(-1px) !important;
    }

    /* Sidebar buttons */
    section[data-testid="stSidebar"] .stButton > button {
        background-color: #f0f0f0 !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        border: 1px solid #d4d4d4 !important;
    }
    section[data-testid="stSidebar"] .stButton > button * {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #e0e0e0 !important;
        border-color: #bbbbbb !important;
    }

    /* Toggle */
    .stToggle label span {
        color: #333333 !important;
        -webkit-text-fill-color: #333333 !important;
    }

    /* Labels */
    .stSelectbox label, .stNumberInput label,
    .stTextInput label, .stFileUploader label,
    .stTextArea label {
        color: #333333 !important;
        -webkit-text-fill-color: #333333 !important;
    }

    /* Chat input */
    [data-testid="stChatInput"] textarea {
        background-color: #ffffff !important;
        border: 1px solid #d4d4d4 !important;
        color: #111111 !important;
        -webkit-text-fill-color: #111111 !important;
    }

    /* Caption text */
    .stCaption, [data-testid="stCaption"] {
        color: #666666 !important;
        -webkit-text-fill-color: #666666 !important;
    }

    /* File uploader */
    .stFileUploader > div {
        background-color: #fafafa !important;
        border: 2px dashed #d4d4d4 !important;
        border-radius: 10px !important;
    }
    .stFileUploader > div:hover {
        border-color: #999999 !important;
    }

    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        font-weight: 700 !important;
        font-size: 2rem !important;
    }
    [data-testid="stMetricLabel"] {
        color: #666666 !important;
        -webkit-text-fill-color: #666666 !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: #fafafa !important;
        border: 1px solid #e5e5e5 !important;
        border-radius: 10px !important;
        padding: 1rem !important;
        margin-bottom: 0.5rem;
    }

    /* Dividers */
    hr {
        border-color: #e5e5e5 !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab"] {
        color: #666666 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #000000 !important;
        border-bottom-color: #000000 !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #ffffff; }
    ::-webkit-scrollbar-thumb {
        background: #d4d4d4;
        border-radius: 3px;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 50px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .badge-online {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
    }
    .badge-offline {
        background-color: #fef2f2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }

    /* Source tag */
    .source-tag {
        display: inline-block;
        padding: 0.15rem 0.5rem;
        background-color: #f5f5f5;
        border: 1px solid #e0e0e0;
        border-radius: 6px;
        font-size: 0.8rem;
        color: #333333 !important;
        -webkit-text-fill-color: #333333 !important;
        margin: 0.1rem;
    }

    /* Doc card */
    .doc-card {
        background-color: #fafafa;
        border: 1px solid #e5e5e5;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
    }
</style>
"""


# ── Session state defaults ──────────────────────────────────────────────
def _init_state():
    defaults = {
        "dark_mode": True,
        "chat_history": [],
        "page": "upload",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Inject theme CSS ────────────────────────────────────────────────────
st.markdown(DARK_CSS if st.session_state.dark_mode else LIGHT_CSS, unsafe_allow_html=True)


# ── Inngest helpers ─────────────────────────────────────────────────────
@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_app", is_production=False)


def _inngest_api_base() -> str:
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")


def _fastapi_base() -> str:
    return os.getenv("FASTAPI_BASE", "http://127.0.0.1:8000")


def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json().get("data", [])


def wait_for_run_output(
    event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5
) -> dict:
    start = time.time()
    last_status = None
    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            last_status = status or last_status
            if status in ("Completed", "Succeeded", "Success", "Finished"):
                return run.get("output") or {}
            if status in ("Failed", "Cancelled"):
                raise RuntimeError(f"Function run {status}")
        if time.time() - start > timeout_s:
            raise TimeoutError(f"Timed out (last status: {last_status})")
        time.sleep(poll_interval_s)


def save_uploaded_file(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.name
    file_path.write_bytes(file.getbuffer())
    return file_path


async def send_ingest_event(file_path: Path) -> None:
    client = get_inngest_client()
    await client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(file_path.resolve()),
                "source_id": file_path.name,
            },
        )
    )


async def send_query_event(question: str, top_k: int) -> str:
    client = get_inngest_client()
    result = await client.send(
        inngest.Event(
            name="rag/query_pdf",
            data={"question": question, "top_k": top_k},
        )
    )
    return result[0]


# ── Sidebar ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 RAG App")
    st.caption("Retrieval-Augmented Generation")

    st.divider()

    # Theme toggle
    theme_label = "🌙 Dark Mode" if st.session_state.dark_mode else "☀️ Light Mode"
    dark = st.toggle(
        theme_label,
        value=st.session_state.dark_mode,
        key="theme_toggle",
    )
    if dark != st.session_state.dark_mode:
        st.session_state.dark_mode = dark
        st.rerun()

    st.divider()

    # Navigation
    st.markdown("#### Navigation")
    nav_options = {
        "📤 Upload Documents": "upload",
        "💬 Ask Questions": "ask",
        "📁 Document Manager": "docs",
    }
    for label, key in nav_options.items():
        if st.button(label, use_container_width=True, key=f"nav_{key}"):
            st.session_state.page = key
            st.rerun()

    st.divider()

    # Quick health check
    st.markdown("#### System Status")
    try:
        resp = requests.get(f"{_fastapi_base()}/health", timeout=3)
        if resp.ok:
            data = resp.json()
            qdrant_status = data.get("qdrant", "unknown")
            api_badge = '<span class="status-badge badge-online">ONLINE</span>'
            q_cls = "badge-online" if qdrant_status == "connected" else "badge-offline"
            q_badge = f'<span class="status-badge {q_cls}">{qdrant_status.upper()}</span>'
            st.markdown(f"API {api_badge}", unsafe_allow_html=True)
            st.markdown(f"Qdrant {q_badge}", unsafe_allow_html=True)
        else:
            st.markdown(
                'API <span class="status-badge badge-offline">ERROR</span>',
                unsafe_allow_html=True,
            )
    except Exception:
        st.markdown(
            'API <span class="status-badge badge-offline">OFFLINE</span>',
            unsafe_allow_html=True,
        )
        st.caption("Start FastAPI server to enable all features.")


# ── Upload Page ─────────────────────────────────────────────────────────
if st.session_state.page == "upload":
    st.markdown("# 📤 Upload Documents")
    st.markdown(
        '<div class="info-card">'
        "Upload <b>PDF</b>, <b>TXT</b>, or <b>DOCX</b> files to ingest into the vector database. "
        "Files are chunked, embedded, and stored for semantic search."
        "</div>",
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Choose files to ingest",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)}** file(s) selected")

        if st.button("🚀 Start Ingestion", use_container_width=True):
            progress = st.progress(0, text="Starting ingestion...")

            for idx, file in enumerate(uploaded_files):
                progress.progress(
                    (idx) / len(uploaded_files),
                    text=f"Processing **{file.name}**...",
                )

                try:
                    path = save_uploaded_file(file)
                    asyncio.run(send_ingest_event(path))
                    time.sleep(0.3)
                    st.success(f"✅ **{file.name}** — ingestion triggered")
                except Exception as e:
                    st.error(f"❌ **{file.name}** — {e}")

            progress.progress(1.0, text="All files processed!")
            st.balloons()


# ── Ask Page ────────────────────────────────────────────────────────────
elif st.session_state.page == "ask":
    st.markdown("# 💬 Ask Your Documents")

    # Chat history display
    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            st.markdown(entry["answer"])
            if entry.get("sources"):
                src_tags = " ".join(
                    f'<span class="source-tag">📄 {s}</span>' for s in entry["sources"]
                )
                st.markdown(f"**Sources:** {src_tags}", unsafe_allow_html=True)
            if entry.get("num_contexts"):
                st.caption(f"Used {entry['num_contexts']} context chunks")

    # Controls row
    col1, col2 = st.columns([3, 1])
    with col2:
        top_k = st.number_input(
            "Chunks to retrieve",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="top_k_input",
        )

    # Chat input
    question = st.chat_input("Ask a question about your documents...")

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                try:
                    event_id = asyncio.run(
                        send_query_event(question.strip(), int(top_k))
                    )
                    output = wait_for_run_output(event_id)
                    answer = output.get("answer", "(No answer)")
                    sources = output.get("sources", [])
                    num_contexts = output.get("num_contexts", 0)

                    st.markdown(answer)
                    if sources:
                        src_tags = " ".join(
                            f'<span class="source-tag">📄 {s}</span>' for s in sources
                        )
                        st.markdown(f"**Sources:** {src_tags}", unsafe_allow_html=True)
                    if num_contexts:
                        st.caption(f"Used {num_contexts} context chunks")

                    st.session_state.chat_history.append(
                        {
                            "question": question,
                            "answer": answer,
                            "sources": sources,
                            "num_contexts": num_contexts,
                        }
                    )

                except TimeoutError:
                    st.error(
                        "⏱️ The query timed out. Make sure Inngest and "
                        "the FastAPI server are running."
                    )
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    # Action buttons
    st.divider()
    btn_col1, btn_col2, _ = st.columns([1, 1, 2])

    with btn_col1:
        if st.button("🗑️ Clear History") and st.session_state.chat_history:
            st.session_state.chat_history = []
            st.rerun()

    with btn_col2:
        if st.session_state.chat_history:
            export_text = "\n\n".join(
                f"Q: {e['question']}\nA: {e['answer']}"
                for e in st.session_state.chat_history
            )
            st.download_button(
                "📥 Export Chat",
                data=export_text,
                file_name="rag_conversation.txt",
                mime="text/plain",
            )


# ── Documents Page ──────────────────────────────────────────────────────
elif st.session_state.page == "docs":
    st.markdown("# 📁 Document Manager")

    # Check if FastAPI is reachable first
    api_available = False
    try:
        health = requests.get(f"{_fastapi_base()}/health", timeout=3)
        api_available = health.ok
    except Exception:
        pass

    if not api_available:
        st.warning(
            "⚠️ **Cannot connect to the API server.**\n\n"
            "The Document Manager requires the FastAPI backend to be running. "
            "Please start it with:\n\n"
            "```\nuvicorn main:app --reload\n```\n\n"
            "Then refresh this page."
        )
    else:
        try:
            resp = requests.get(f"{_fastapi_base()}/stats", timeout=10)
            if resp.ok:
                stats = resp.json()
                total_points = stats.get("total_points", 0)
                sources = stats.get("sources", [])
                dimension = stats.get("vector_dimension", 0)

                # Metrics row
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Vectors", f"{total_points:,}")
                m2.metric("Documents", len(sources))
                m3.metric("Dimensions", f"{dimension:,}")

                st.divider()

                if sources:
                    st.markdown("### Ingested Documents")

                    for src in sources:
                        col_name, col_action = st.columns([5, 1])
                        with col_name:
                            st.markdown(
                                f'<div class="info-card">📄 <b>{src}</b></div>',
                                unsafe_allow_html=True,
                            )
                        with col_action:
                            if st.button("🗑️ Delete", key=f"del_{src}", help=f"Delete {src}"):
                                try:
                                    del_resp = requests.post(
                                        f"{_fastapi_base()}/delete_source",
                                        params={"source_id": src},
                                        timeout=10,
                                    )
                                    if del_resp.ok:
                                        result = del_resp.json()
                                        st.success(
                                            f"Deleted {result.get('deleted', 0)} "
                                            f"vectors for **{src}**"
                                        )
                                        time.sleep(1)
                                        st.rerun()
                                    else:
                                        st.error("Failed to delete.")
                                except Exception as e:
                                    st.error(f"Error: {e}")
                else:
                    st.info("📭 No documents ingested yet. Upload some files to get started!")
            else:
                st.error("Could not fetch stats from the API server.")
        except Exception as e:
            st.error(f"Error loading document stats: {e}")