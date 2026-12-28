import hashlib
import io
import time

import chromadb
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-flash-lite-latest"]
EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 20
PAUSE_SECONDS = 15
UNKNOWN = "I don't know based on this document."

STYLE = """
<style>
.banner {
    background: linear-gradient(120deg, #4f46e5, #9333ea, #db2777);
    color: white; padding: 2rem; border-radius: 18px;
    text-align: center; margin-bottom: 1.5rem;
}
.banner h1 { color: white; margin: 0; padding: 0; }
.banner p { margin: 0.5rem 0 0; font-size: 1.1rem; }
.card {
    color: white; padding: 1rem; border-radius: 14px;
    text-align: center; margin-bottom: 1rem;
}
.card div { font-size: 2rem; }
.blue { background: #2563eb; }
.purple { background: #7c3aed; }
.pink { background: #be185d; }
.stButton button, .stFormSubmitButton button {
    background: linear-gradient(90deg, #4f46e5, #db2777);
    color: white; border: none; border-radius: 30px; padding: 0.5rem 2rem;
}
.stButton button:hover, .stFormSubmitButton button:hover {
    color: white; filter: brightness(1.15);
}
</style>
"""

st.set_page_config(page_title="PDF Answer Desk", page_icon="📚")


@st.cache_resource
def get_ai():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


@st.cache_resource
def get_db():
    return chromadb.PersistentClient(path="chroma_db")


@st.cache_data(show_spinner="Reading the PDF...", max_entries=3)
def read_chunks(data, size=1000, overlap=200):
    chunks = []
    for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1):
        text = page.extract_text() or ""
        for start in range(0, len(text), size - overlap):
            piece = text[start:start + size].strip()
            if piece:
                chunks.append({"page": number, "text": piece})
    return chunks


def embed(texts, task):
    result = get_ai().models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task, output_dimensionality=768),
    )
    return [e.values for e in result.embeddings]


def prepare(chunks, store):
    done = store.count()
    bar = st.progress(done / len(chunks), text="⏳ Preparing the document...")
    for i in range(done, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        store.upsert(
            ids=[str(i + j) for j in range(len(batch))],
            documents=texts,
            embeddings=embed(texts, "RETRIEVAL_DOCUMENT"),
            metadatas=[{"page": c["page"]} for c in batch],
        )
        finished = i + len(batch)
        bar.progress(finished / len(chunks), text=f"⏳ Prepared {finished} of {len(chunks)}")
        if finished < len(chunks):
            time.sleep(PAUSE_SECONDS)


@st.spinner("🔎 Finding the answer, please wait...", show_time=True)
def answer(question, store):
    found = store.query(
        query_embeddings=embed([question], "RETRIEVAL_QUERY"),
        n_results=5,
    )
    sources = list(zip(found["documents"][0], found["metadatas"][0]))
    context = "\n\n".join(f"[Page {info['page']}]\n{text}" for text, info in sources)
    rules = (
        "Answer only from the document extracts. "
        "Reply in the same language as the question. "
        "Mention the page numbers you used. "
        "If the extracts do not contain the answer, say this in the "
        f"language of the question: {UNKNOWN}"
    )

    for model in MODELS:
        try:
            reply = get_ai().models.generate_content(
                model=model,
                contents=f"Document extracts:\n{context}\n\nQuestion: {question}",
                config=types.GenerateContentConfig(system_instruction=rules),
            )
            return reply.text, sources
        except Exception as error:
            last_error = error
            time.sleep(3)
    raise last_error


st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(
    '<div class="banner"><h1>📚 PDF Answer Desk</h1>'
    "<p>Ask your PDF anything and get answers with page numbers</p></div>",
    unsafe_allow_html=True,
)

steps = [("blue", "📤", "1. Upload"), ("purple", "⚙️", "2. Prepare"), ("pink", "💬", "3. Ask")]
for column, (colour, icon, label) in zip(st.columns(3), steps):
    column.markdown(
        f'<div class="card {colour}"><div>{icon}</div><b>{label}</b></div>',
        unsafe_allow_html=True,
    )

with st.sidebar:
    st.header("ℹ️ About")
    st.write("Answers come only from the PDF you upload.")
    st.warning("Don't upload private documents. The text is sent to Google's AI.", icon="🔒")
    st.info("AI can make mistakes. Check the source page.", icon="✅")

file = st.file_uploader("📤 Upload a PDF", type="pdf")

if not file:
    st.stop()

try:
    chunks = read_chunks(file.getvalue())
except Exception:
    st.error("This PDF could not be read. Please try another one.", icon="❌")