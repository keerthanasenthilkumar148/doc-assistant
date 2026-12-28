import hashlib
import io
import time

import chromadb
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

MODELS = ["gemini-flash-lite-latest", "gemini-3.5-flash", "gemini-3.8-flash"]
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1800
OVERLAP = 200
BATCH_SIZE = 30
RESULTS = 4
UNKNOWN = "I don't know based on this document."

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
h1, h2, h3, p, button, input, textarea { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 860px; padding-top: 3.5rem; }
.hero {
    background: linear-gradient(135deg, #0f172a, #312e81 55%, #6d28d9);
    border-radius: 22px; padding: 2.8rem 2rem; text-align: center;
    box-shadow: 0 18px 40px rgba(49, 46, 129, .25); margin-bottom: 1.6rem;
}
.hero h1 { color: #fff; font-weight: 800; font-size: 2.4rem; margin: 0; padding: 0; }
.hero p { color: #c7d2fe; margin: .7rem 0 0; font-size: 1.05rem; }
.grid { display: flex; flex-wrap: wrap; gap: 1rem; margin-bottom: 1.6rem; }
.card {
    flex: 1 1 200px; background: #fff; border: 1px solid #e2e8f0;
    border-radius: 16px; padding: 1.2rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, .06); transition: .2s;
}
.card:hover { transform: translateY(-4px); box-shadow: 0 12px 24px rgba(79, 70, 229, .18); }
.card span { font-size: 1.8rem; }
.card h4 { margin: .5rem 0 .2rem; padding: 0; color: #1e1b4b; }
.card p { margin: 0; color: #475569; font-size: .9rem; }
[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #818cf8; border-radius: 16px; background: #eef2ff;
}
.stButton button { border-radius: 10px; font-weight: 600; }
.foot { text-align: center; color: #64748b; font-size: .8rem; margin-top: 2rem; }
</style>
"""

HERO = """
<div class="hero">
  <h1>📚 PDF Answer Desk</h1>
  <p>Ask questions about your PDF and get answers with page numbers</p>
</div>
"""

CARDS = """
<div class="grid">
  <div class="card"><span>📤</span><h4>Upload</h4><p>Add any PDF with selectable text.</p></div>
  <div class="card"><span>⚡</span><h4>Prepare</h4><p>The document is indexed for search.</p></div>
  <div class="card"><span>💬</span><h4>Ask</h4><p>Get answers with their source pages.</p></div>
</div>
"""

st.set_page_config(page_title="PDF Answer Desk", page_icon="📚")


@st.cache_resource
def get_ai():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


@st.cache_resource
def get_db():
    return chromadb.PersistentClient(path="chroma_db")


@st.cache_data(show_spinner="Reading the PDF...", max_entries=3)
def read_chunks(data):
    chunks = []
    for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1):
        text = page.extract_text() or ""
        for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
            piece = text[start:start + CHUNK_SIZE].strip()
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


def embed_with_retry(texts, bar, progress):
    for attempt in range(6):
        try:
            return embed(texts, "RETRIEVAL_DOCUMENT")
        except Exception as error:
            if "429" not in str(error) or attempt == 5:
                raise
            bar.progress(progress, text="⏸️ Free limit reached, waiting 30 seconds...")
            time.sleep(30)


def prepare(chunks, store):
    done = store.count()
    bar = st.progress(done / len(chunks), text="⏳ Preparing the document...")
    for i in range(done, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        store.upsert(
            ids=[str(i + j) for j in range(len(batch))],
            documents=texts,
            embeddings=embed_with_retry(texts, bar, i / len(chunks)),
            metadatas=[{"page": c["page"]} for c in batch],
        )
        finished = i + len(batch)
        bar.progress(finished / len(chunks), text=f"⏳ Prepared {finished} of {len(chunks)}")


def answer(question, store, box):
    found = store.query(
        query_embeddings=embed([question], "RETRIEVAL_QUERY"),
        n_results=RESULTS,
    )
    sources = list(zip(found["documents"][0], found["metadatas"][0]))
    context = "\n\n".join(f"[Page {info['page']}]\n{text}" for text, info in sources)
    rules = (
        "Answer only from the document extracts. Be brief and direct. "
        "Reply in the same language as the question. "
        "Mention the page numbers you used. "
        "If the extracts do not contain the answer, say this in the "
        f"language of the question: {UNKNOWN}"
    )

    last_error = RuntimeError("No answer was returned.")
    for model in MODELS:
        try:
            text = ""
            stream = get_ai().models.generate_content_stream(
                model=model,
                contents=f"Document extracts:\n{context}\n\nQuestion: {question}",
                config=types.GenerateContentConfig(system_instruction=rules),
            )
            for part in stream:
                text += part.text or ""
                box.markdown(text)
            if text:
                return text, sources
        except Exception as error:
            last_error = error
            time.sleep(1)
    raise last_error


def show_sources(sources):
    with st.expander("📄 View sources"):
        for source, info in sources:
            st.caption(f"Page {info['page']}")
            st.text(source)


def show_message(message):
    avatar = "🧑‍🎓" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["text"])
        if message.get("sources"):
            show_sources(message["sources"])


st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(HERO, unsafe_allow_html=True)

with st.sidebar:
    st.header("📚 PDF Answer Desk")
    st.write("Answers come only from the PDF you upload.")
    st.warning("Don't upload private documents. The text is sent to Google's AI.", icon="🔒")
    st.info("AI can make mistakes. Check the source page.", icon="✅")

file = st.file_uploader("Upload your PDF", type="pdf")

if not file:
    st.markdown(CARDS, unsafe_allow_html=True)
    st.markdown('<div class="foot">Built with Python, Streamlit and Gemini</div>',
                unsafe_allow_html=True)
    st.stop()

try:
    chunks = read_chunks(file.getvalue())
except Exception:
    st.error("This PDF could not be read. Please try another one.", icon="❌")
    st.stop()

if not chunks:
    st.error("No text found. This may be a scanned PDF.", icon="❌")
    st.stop()

name = f"doc_{hashlib.md5(file.getvalue()).hexdigest()}_{CHUNK_SIZE}"
store = get_db().get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

if store.count() < len(chunks):
    st.info("Prepare this document once. Large files take a few minutes.", icon="⚙️")
    if st.button("⚡ Prepare document", type="primary", width="stretch"):
        try:
            prepare(chunks, store)
        except Exception as error:
            st.error("Preparation paused. Wait a minute and click again.", icon="⏸️")
            st.caption(str(error))
            st.stop()
        st.rerun()
    st.stop()

if st.session_state.get("document") != name:
    st.session_state.document = name
    st.session_state.messages = []

left, middle, right = st.columns(3)
left.metric("📄 Pages with text", len({c["page"] for c in chunks}))
middle.metric("🧩 Sections", len(chunks))
right.metric("✅ Status", "Ready")

for message in st.session_state.messages:
    show_message(message)

question = st.chat_input("Ask a question about your PDF...")

if question:
    asked = {"role": "user", "text": question}
    show_message(asked)
    with st.chat_message("assistant", avatar="🤖"):
        box = st.empty()
        try:
            with st.spinner("🔎 Searching your document...", show_time=True):
                text, sources = answer(question, store, box)
        except Exception as error:
            st.error("The AI is busy or the free limit is reached. Try again later.", icon="⚠️")
            st.caption(str(error))
            st.stop()
        show_sources(sources)
    st.session_state.messages += [asked, {"role": "assistant", "text": text, "sources": sources}]

if st.session_state.messages:
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()