import os
from pathlib import Path
import chromadb
import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

PDF_DIR = Path("pdfs")
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"  # check available models with client.models.list()
EMBED_BATCH_SIZE = 50

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_or_create_collection(name="docs")


# ---------- 1. INDEXING ----------
def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks so context is not cut abruptly."""
    cleaned = " ".join(text.split())
    chunks, start = [], 0
    while start < len(cleaned):
        chunk = cleaned[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed(texts: list[str], task_type: str) -> list[list[float]]:
    """Embed texts in batches to respect Gemini API batch size limits."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in response.embeddings)
    return vectors


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract (1-based page_number, text) pairs from a selectable-text PDF."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((page_num, text))
    return pages


def index_pdf(pdf_path: Path) -> None:
    """Chunk, embed, and upsert a single PDF into ChromaDB with page metadata."""
    pages = extract_pdf_pages(pdf_path)
    if not pages:
        print(f"Skipping '{pdf_path.name}': no selectable text found (may be scanned).")
        return

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for page_num, text in pages:
        for chunk_idx, chunk in enumerate(chunk_text(text)):
            ids.append(f"{pdf_path.name}::p{page_num}::c{chunk_idx}")
            documents.append(chunk)
            metadatas.append({"source": pdf_path.name, "page": page_num})

    for i in range(0, len(documents), EMBED_BATCH_SIZE):
        batch_docs = documents[i : i + EMBED_BATCH_SIZE]
        collection.upsert(
            ids=ids[i : i + EMBED_BATCH_SIZE],
            documents=batch_docs,
            embeddings=embed(batch_docs, "RETRIEVAL_DOCUMENT"),
            metadatas=metadatas[i : i + EMBED_BATCH_SIZE],
        )

    print(f"Indexed {len(documents)} chunks from '{pdf_path.name}' ({len(pages)} pages)")


def sync_pdfs(pdf_dir: Path = PDF_DIR) -> None:
    """Index any PDF in pdf_dir that has not been indexed yet."""
    pdf_dir.mkdir(exist_ok=True)
    existing = collection.get(include=["metadatas"])
    indexed_sources = {
        m["source"] for m in (existing["metadatas"] or []) if m and "source" in m
    }

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in '{pdf_dir}/'. Add .pdf files and restart.")
        return

    for pdf_path in pdf_files:
        if pdf_path.name in indexed_sources:
            continue
        print(f"Indexing '{pdf_path.name}'...")
        index_pdf(pdf_path)


# ---------- 2. RETRIEVAL ----------
def retrieve(question: str, k: int = 5) -> list[tuple[str, dict]]:
    results = collection.query(
        query_embeddings=embed([question], "RETRIEVAL_QUERY"),
        n_results=k,
        include=["documents", "metadatas"],
    )
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    return list(zip(docs, metas))


# ---------- 3. GENERATION ----------
def ask(question: str) -> str:
    hits = retrieve(question)
    if not hits:
        return "No indexed content found to answer that question."

    context = "\n\n---\n\n".join(
        f"[Source: {meta.get('source', 'unknown')}, page {meta.get('page', '?')}]\n{doc}"
        for doc, meta in hits
    )
    prompt = f"""Answer the question using ONLY the context below.
Cite the source file and page number when available.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {question}"""
    response = client.models.generate_content(model=GEN_MODEL, contents=prompt)
    return response.text


if __name__ == "__main__":
    sync_pdfs()

    while True:
        q = input("\nQuestion (empty to quit): ").strip()
        if not q:
            break
        print("\n" + ask(q))
