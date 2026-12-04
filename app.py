import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

import tempfile
import os
import uuid

# ========================= PAGE CONFIG =========================

st.set_page_config(
    page_title="AI RAG PDF Assistant",
    page_icon="🤖",
    layout="wide"
)

# ========================= CUSTOM CSS =========================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e293b,
        #111827
    );
    color: white;
}

/* Hide Streamlit Header */
header {
    visibility: hidden;
}

/* Main Title */
.main-title {
    font-size: 60px;
    font-weight: bold;
    text-align: center;
    background: linear-gradient(
        90deg,
        #38bdf8,
        #818cf8,
        #c084fc
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-top: 20px;
    margin-bottom: 10px;
}

/* Subtitle */
.sub-text {
    text-align: center;
    color: #cbd5e1;
    font-size: 20px;
    margin-bottom: 40px;
}

/* Upload Box */
section[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    padding: 25px;
    border-radius: 20px;
    backdrop-filter: blur(12px);
}

/* Text Input */
.stTextInput > div > div > input {
    background-color: rgba(255,255,255,0.08);
    color: white;
    border-radius: 14px;
    border: 1px solid #38bdf8;
    padding: 14px;
    font-size: 17px;
}

/* Input Placeholder */
input::placeholder {
    color: #cbd5e1 !important;
}

/* Buttons */
.stButton > button {
    width: 100%;
    background: linear-gradient(
        90deg,
        #06b6d4,
        #3b82f6,
        #8b5cf6
    );
    color: white;
    font-size: 18px;
    font-weight: bold;
    border-radius: 14px;
    border: none;
    padding: 14px;
    transition: 0.3s;
}

/* Button Hover */
.stButton > button:hover {
    transform: scale(1.02);
    box-shadow: 0px 0px 20px rgba(59,130,246,0.6);
}

/* Chunk Counter */
.chunk-box {
    background: linear-gradient(
        90deg,
        #0ea5e9,
        #6366f1
    );
    padding: 14px;
    border-radius: 14px;
    text-align: center;
    color: white;
    font-weight: bold;
    font-size: 18px;
    margin-top: 20px;
    margin-bottom: 20px;
}

/* Response Box */
.response-box {
    background: rgba(255,255,255,0.05);
    padding: 30px;
    border-radius: 20px;
    border: 1px solid rgba(255,255,255,0.1);
    backdrop-filter: blur(12px);
    margin-top: 20px;
    color: white;
    line-height: 1.9;
    font-size: 18px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #020617;
}

/* Success Message */
.stAlert {
    border-radius: 15px;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 10px;
}

::-webkit-scrollbar-thumb {
    background: #3b82f6;
    border-radius: 10px;
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8;
    margin-top: 40px;
    font-size: 15px;
}

</style>
""", unsafe_allow_html=True)

# ========================= HERO SECTION =========================

st.markdown("""
<div class="main-title">
    🤖 AI RAG PDF Assistant
</div>

<div class="sub-text">
    Upload PDFs • Retrieve Knowledge • Ask Questions • Powered by Groq + LangChain
</div>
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

# ========================= FILE UPLOAD =========================

uploaded_file = st.file_uploader(
    "📂 Upload your PDF",
    type="pdf"
)

# ========================= PROCESS PDF =========================

if uploaded_file is not None:

    st.success("✅ PDF Uploaded Successfully")

    file_key = f"{uploaded_file.name}-{uploaded_file.size}"

    # Build the vector store only ONCE per uploaded file.
    # (Rebuilding on every rerun added duplicate chunks to Chroma,
    #  which pushed other projects out of the retrieved results.)
    if st.session_state.get("file_key") != file_key:

        with st.spinner("Reading and indexing your PDF... 📖"):

            # Save temporary PDF
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp_file:

                tmp_file.write(uploaded_file.getvalue())

                temp_pdf_path = tmp_file.name

            # Load PDF
            loader = PyPDFLoader(temp_pdf_path)

            documents = loader.load()

            # ========================= TEXT SPLITTING =========================

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            new_chunks = text_splitter.split_documents(documents)

            if len(new_chunks) == 0:
                st.error(
                    "No text could be extracted from this PDF. "
                    "It may be a scanned or image-based PDF."
                )
                st.stop()

            # ========================= EMBEDDINGS =========================

            embeddings = load_embeddings()

            # ========================= VECTOR DATABASE =========================

            # Unique collection name so nothing is shared or duplicated
            new_vectorstore = Chroma.from_documents(
                documents=new_chunks,
                embedding=embeddings,
                collection_name=f"pdf_{uuid.uuid4().hex}"
            )

            st.session_state["file_key"] = file_key
            st.session_state["chunks"] = new_chunks
            st.session_state["vectorstore"] = new_vectorstore

    chunks = st.session_state["chunks"]
    vectorstore = st.session_state["vectorstore"]

    # ========================= CHUNK DISPLAY =========================

    st.markdown(
        f'''
        <div class="chunk-box">
            📚 Total Chunks Created: {len(chunks)}
        </div>
        ''',
        unsafe_allow_html=True
    )

    # ========================= RETRIEVER =========================

    # Small PDFs (like resumes) have only a few chunks,
    # so fetch most of them to avoid missing information.
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": min(10, len(chunks))}
    )

    # ========================= QUESTION INPUT =========================

    question = st.text_input(
        "💬 Ask a question from the PDF"
    )

    # ========================= RESPONSE BUTTON =========================

    if st.button("🚀 Generate Response"):

        if question:

            with st.spinner("Thinking... 🤔"):

                # Retrieve relevant chunks
                retrieved_docs = retriever.invoke(question)

                # Combine context
                context = "\n\n".join(
                    [doc.page_content for doc in retrieved_docs]
                )

                # ===== DEBUG: shows what the model actually received =====
                # Delete this block once everything works well.
                with st.expander("🔍 Retrieved context (debug)"):
                    st.text(context)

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

                # ========================= GENERATE RESPONSE =========================

                response = llm.invoke(final_prompt)

                # ========================= RESPONSE TITLE =========================

                st.markdown("""
                <h2 style='color:#38bdf8; margin-top:30px;'>
                    🤖 RAG Response
                </h2>
                """, unsafe_allow_html=True)

                # ========================= RESPONSE BOX =========================

                st.markdown(
                    f'''
                    <div class="response-box">
                        {response.content}
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

# ========================= FOOTER =========================

st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit, LangChain, Groq, ChromaDB & HuggingFace Embeddings
</div>
""", unsafe_allow_html=True)
