import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

import base64
import html
import tempfile
import os
import uuid

# ========================= PAGE CONFIG =========================

st.set_page_config(
    page_title="AI RAG PDF Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================= CUSTOM CSS =========================

st.markdown("""
<style>

/* ---------- Base ---------- */
.stApp {
    background: #1b1e26;
    color: #e5e7eb;
}

/* Keep the header (so the sidebar toggle still works) but make it invisible */
header[data-testid="stHeader"] {
    background: transparent;
}
#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 1rem;
    max-width: 100%;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: #14161c;
    border-right: 1px solid rgba(255,255,255,0.06);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 4px 0 22px 0;
}
.brand-logo {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    border: 3px solid #e5e7eb;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 20px;
    color: #e5e7eb;
}
.brand-name {
    font-size: 21px;
    font-weight: 700;
    color: #f3f4f6;
}

.kb-title {
    font-size: 17px;
    font-weight: 600;
    color: #9ca3af;
    margin: 26px 0 10px 0;
}

/* Upload button (restyles the file uploader) */
[data-testid="stFileUploaderDropzone"] {
    background: transparent;
    border: none;
    padding: 0;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
    display: none;
}
[data-testid="stFileUploaderDropzone"] button {
    width: 100%;
    background: #5b5ce6;
    color: #ffffff;
    border: none;
    border-radius: 12px;
    padding: 14px 10px;
    font-size: 0;
    transition: background 0.2s;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background: #6d6ef0;
}
[data-testid="stFileUploaderDropzone"] button::after {
    content: "+  Upload Document";
    font-size: 16px;
    font-weight: 600;
}
/* The knowledge base list below replaces the uploader's own file list */
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFileList"],
[data-testid="stFileUploaderPagination"] {
    display: none !important;
}

/* Knowledge base items (radio buttons styled as cards) */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 8px;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px;
    padding: 12px 14px;
    width: 100%;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: rgba(91,92,230,0.22);
    border-color: #5b5ce6;
}

section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background: transparent;
    color: #9ca3af;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 8px;
    margin-top: 10px;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    color: #f87171;
    border-color: #f87171;
}

/* ---------- Panels ---------- */
.panel-title {
    font-size: 21px;
    font-weight: 700;
    color: #f3f4f6;
    padding-bottom: 14px;
    margin-bottom: 12px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
}

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
    background: transparent;
    padding: 6px 0;
    gap: 12px;
}

/* Assistant bubble: light gray, like the reference */
[data-testid="stChatMessageContent"] {
    background: #e5e7eb;
    border-radius: 18px;
    padding: 14px 20px;
    width: fit-content;
    max-width: 88%;
}
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li,
[data-testid="stChatMessageContent"] span,
[data-testid="stChatMessageContent"] strong,
[data-testid="stChatMessageContent"] h1,
[data-testid="stChatMessageContent"] h2,
[data-testid="stChatMessageContent"] h3 {
    color: #111827;
    font-size: 16px;
    line-height: 1.7;
}

/* User bubble: dark indigo, aligned right */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: #3b3f63;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] span,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] li {
    color: #ffffff;
}

/* Chat input */
[data-testid="stChatInput"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 16px;
}
[data-testid="stChatInput"] textarea {
    color: #f3f4f6;
}

/* ---------- Document viewer ---------- */
.doc-head {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 16px;
}
.doc-icon {
    width: 40px;
    height: 48px;
    border-radius: 6px;
    background: #f3f4f6;
    color: #dc2626;
    font-size: 11px;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
}
.doc-name {
    font-size: 18px;
    font-weight: 600;
    color: #f3f4f6;
    word-break: break-all;
}
.viewer-frame {
    width: 100%;
    height: 560px;
    border: none;
    border-radius: 10px;
    background: #ffffff;
}

/* ---------- Empty states ---------- */
.empty-state {
    text-align: center;
    color: #9ca3af;
    padding: 90px 20px;
    font-size: 17px;
    line-height: 1.7;
}
.empty-state b {
    color: #e5e7eb;
    font-size: 20px;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}
::-webkit-scrollbar-thumb {
    background: #4b5563;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)

# ========================= LOAD ENV =========================

load_dotenv()

# ========================= API KEY =========================

groq_api_key = os.getenv("GROQ_API_KEY")

# Fallback: read from Streamlit secrets if env var is not set
if not groq_api_key:
    try:
        groq_api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        groq_api_key = None

if not groq_api_key:
    st.error(
        "GROQ_API_KEY not found. Add it in Streamlit "
        "Manage app → Settings → Secrets."
    )
    st.stop()

# ========================= MODEL NAME =========================
# llama-3.3-70b-versatile was retired by Groq on 16 Aug 2026.
# You can override the model from Streamlit Secrets with GROQ_MODEL.

try:
    MODEL_NAME = st.secrets.get("GROQ_MODEL", "openai/gpt-oss-120b")
except Exception:
    MODEL_NAME = "openai/gpt-oss-120b"

# ========================= CREATE LLM =========================

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name=MODEL_NAME,
    temperature=0
)

# ========================= EMBEDDINGS (CACHED) =========================

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ========================= HELPERS =========================

def format_size(num_bytes):
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / 1024:.0f} KB"


def build_document(uploaded_pdf):
    """Read a PDF, split it, and index it in its own Chroma collection."""

    pdf_bytes = uploaded_pdf.getvalue()

    # Save temporary PDF
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        tmp_file.write(pdf_bytes)

        temp_pdf_path = tmp_file.name

    try:
        # Load PDF
        loader = PyPDFLoader(temp_pdf_path)

        documents = loader.load()
    finally:
        os.remove(temp_pdf_path)

    # Text splitting
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    if len(chunks) == 0:
        return None

    # Embeddings + vector database (unique collection per document)
    embeddings = load_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"pdf_{uuid.uuid4().hex}"
    )

    return {
        "name": uploaded_pdf.name,
        "size": len(pdf_bytes),
        "bytes": pdf_bytes,
        "chunk_count": len(chunks),
        "vectorstore": vectorstore
    }


def generate_answer(doc, question):
    """Retrieve relevant chunks from the document and ask the LLM."""

    # Small PDFs (like resumes) have only a few chunks,
    # so fetch most of them to avoid missing information.
    retriever = doc["vectorstore"].as_retriever(
        search_kwargs={"k": min(10, doc["chunk_count"])}
    )

    # Retrieve relevant chunks
    retrieved_docs = retriever.invoke(question)

    # Combine context
    context = "\n\n".join(
        [d.page_content for d in retrieved_docs]
    )

    # ========================= PROMPT =========================

    prompt = ChatPromptTemplate.from_template(
        """
        You are a helpful AI assistant. The context below is text
        extracted from a PDF document (for example a resume).

        Answer the question using the context. You may summarize,
        list, or combine information from different parts of it.

        If the question asks for a list (for example projects,
        skills, companies or certifications), list ALL the items
        you can find in the context, not just the first one.
        Go through the whole context carefully before answering.

        Only if the context truly has nothing relevant to the
        question, say:
        "Answer not found in the uploaded PDF."

        Context:
        {context}

        Question:
        {question}
        """
    )

    # Final Prompt
    final_prompt = prompt.format(
        context=context,
        question=question
    )

    # Generate response
    response = llm.invoke(final_prompt)

    return response.content


# ========================= SESSION STATE =========================

if "docs" not in st.session_state:
    st.session_state["docs"] = {}

if "chats" not in st.session_state:
    st.session_state["chats"] = {}

if "uploader_version" not in st.session_state:
    st.session_state["uploader_version"] = 0

# ========================= SIDEBAR =========================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-logo">R</div>
        <div class="brand-name">RAG Assistant</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload Document",
        type="pdf",
        accept_multiple_files=True,
        key=f"uploader_{st.session_state['uploader_version']}",
        label_visibility="collapsed"
    )

    # Index every newly uploaded PDF (only once per file)
    current_keys = []
    newly_added = []

    for f in uploaded_files or []:

        key = f"{f.name}-{f.size}"

        if key not in st.session_state["docs"]:

            with st.spinner(f"Reading {f.name}..."):

                new_doc = build_document(f)

            if new_doc is None:
                st.error(
                    f"No text could be found in {f.name}. "
                    "It may be a scanned or image-based PDF."
                )
                continue

            st.session_state["docs"][key] = new_doc
            st.session_state["chats"].setdefault(key, [])
            newly_added.append(key)

        current_keys.append(key)

    ready_keys = [k for k in current_keys if k in st.session_state["docs"]]

    st.markdown('<div class="kb-title">Knowledge Base</div>', unsafe_allow_html=True)

    if ready_keys:

        # Make the newest upload the active document
        if newly_added:
            st.session_state["active_doc"] = newly_added[-1]
        elif st.session_state.get("active_doc") not in ready_keys:
            st.session_state["active_doc"] = ready_keys[0]

        st.radio(
            "Knowledge Base",
            options=ready_keys,
            format_func=lambda k: (
                f"📄 {st.session_state['docs'][k]['name']}  ·  "
                f"{format_size(st.session_state['docs'][k]['size'])}"
            ),
            key="active_doc",
            label_visibility="collapsed"
        )

        if st.button("🗑  Clear all documents"):
            st.session_state["docs"] = {}
            st.session_state["chats"] = {}
            st.session_state["uploader_version"] += 1
            st.rerun()

    else:
        st.caption("No documents yet. Upload a PDF to get started.")

# ========================= ACTIVE DOCUMENT =========================

active_key = st.session_state.get("active_doc") if ready_keys else None
doc = st.session_state["docs"].get(active_key) if active_key else None

# ========================= MAIN LAYOUT =========================

chat_col, viewer_col = st.columns([3, 2], gap="large")

# ---------- Chat ----------

with chat_col:

    st.markdown('<div class="panel-title">Chat</div>', unsafe_allow_html=True)

    chat_box = st.container(height=540, border=False)

    question = st.chat_input(
        "Ask your documents...",
        disabled=(doc is None)
    )

    with chat_box:

        if doc is None:

            st.markdown("""
            <div class="empty-state">
                <b>Upload a PDF to start chatting</b><br>
                Use the Upload Document button in the sidebar,<br>
                then ask anything about your file.
            </div>
            """, unsafe_allow_html=True)

        else:

            history = st.session_state["chats"].setdefault(active_key, [])

            if not history:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(
                        f"Hi! I've read **{doc['name']}**. "
                        "Ask me anything about it."
                    )

            for message in history:
                with st.chat_message(
                    message["role"],
                    avatar="🧑" if message["role"] == "user" else "🤖"
                ):
                    st.markdown(message["content"])

            if question:

                history.append({"role": "user", "content": question})

                with st.chat_message("user", avatar="🧑"):
                    st.markdown(question)

                with st.chat_message("assistant", avatar="🤖"):

                    with st.spinner("Thinking... 🤔"):
                        try:
                            answer = generate_answer(doc, question)
                        except Exception as error:
                            answer = (
                                "Sorry, I couldn't get an answer this time. "
                                f"Please try again.\n\n`{error}`"
                            )

                    st.markdown(answer)

                history.append({"role": "assistant", "content": answer})

# ---------- Document viewer ----------

with viewer_col:

    st.markdown('<div class="panel-title">Document Viewer</div>', unsafe_allow_html=True)

    if doc is None:

        st.markdown("""
        <div class="empty-state">
            <b>No document selected</b><br>
            Your PDF will appear here after you upload it.
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown(
            f"""
            <div class="doc-head">
                <div class="doc-icon">PDF</div>
                <div class="doc-name">{html.escape(doc['name'])}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        pdf_b64 = base64.b64encode(doc["bytes"]).decode("utf-8")

        st.markdown(
            f"""
            <iframe class="viewer-frame"
                src="data:application/pdf;base64,{pdf_b64}"
                type="application/pdf"></iframe>
            """,
            unsafe_allow_html=True
        )

        st.download_button(
            "⬇  Download PDF",
            data=doc["bytes"],
            file_name=doc["name"],
            mime="application/pdf",
            use_container_width=True
        )
