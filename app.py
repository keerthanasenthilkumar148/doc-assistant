import hashlib
import time

import chromadb
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-flash-lite-latest"]

ai = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


@st.cache_resource
def get_db():
    return chromadb.PersistentClient(path="chroma_db")


db = get_db()


def make_chunks(pages, size=1000, overlap=200):
    chunks = []
    for number, text in pages:
        for start in range(0, len(text), size - overlap):
            piece = text[start:start + size].strip()
            if piece:
                chunks.append({"page": number, "text": piece})
    return chunks


def embed(texts, task):
    result = ai.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(task_type=task, output_dimensionality=768),
    )
    return [e.values for e in result.embeddings]


@st.spinner("Finding the answer, please wait...", show_time=True)
def answer(question, store):
    found = store.query(
        query_embeddings=embed([question], "RETRIEVAL_QUERY"),
        n_results=5,
    )
    sources = list(zip(found["documents"][0], found["metadatas"][0]))
    context = "\n\n".join(f"[Page {info['page']}]\n{text}" for text, info in sources)

    for model in MODELS:
        try:
            reply = ai.models.generate_content(
                model=model,
                contents=f"Document extracts:\n{context}\n\nQuestion: {question}",
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "Answer only from the document extracts. "
                        "Mention the page numbers you used. "
                        "If the extracts do not contain the answer, reply exactly: "
                        "I don't know based on this document."
                    )
                ),
            )
            return reply.text, sources
        except Exception as error:
            last_error = error
            time.sleep(3)
    raise last_error


st.title("Document Assistant")

file = st.file_uploader("Upload a PDF", type="pdf")

if file:
    with st.spinner("Reading the PDF..."):
        reader = PdfReader(file)
        pages = [(n, p.extract_text() or "") for n, p in enumerate(reader.pages, start=1)]
        chunks = make_chunks(pages)

    name = "doc_" + hashlib.md5(file.getvalue()).hexdigest()
    store = db.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    done = store.count()
    st.write(f"Saved {done} of {len(chunks)} chunks")

    if done < len(chunks) and st.button("Prepare document"):
        bar = st.progress(done / len(chunks))
        for i in range(done, len(chunks), 20):
            batch = chunks[i:i + 20]
            texts = [c["text"] for c in batch]
            try:
                vectors = embed(texts, "RETRIEVAL_DOCUMENT")
            except Exception as error:
                st.error(f"Stopped: {error}")
                st.stop()
            store.add(
                ids=[str(i + j) for j in range(len(batch))],
                documents=texts,
                embeddings=vectors,
                metadatas=[{"page": c["page"]} for c in batch],
            )
            bar.progress((i + len(batch)) / len(chunks))
            time.sleep(15)
        st.rerun()

    if done == len(chunks):
        question = st.text_input("Ask a question about the document")
        if question:
            try:
                text, sources = answer(question, store)
            except Exception as error:
                st.error(f"Could not answer: {error}")
                st.stop()

            st.write(text)
            with st.expander("Sources used"):
                for source, info in sources:
                    st.subheader(f"Page {info['page']}")
                    st.text(source)