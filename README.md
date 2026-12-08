# Local PDF RAG with Gemini & ChromaDB

A lightweight Retrieval-Augmented Generation (RAG) CLI in Python that indexes multi-page PDF documents locally using [ChromaDB](https://www.trychroma.com/) and answers questions grounded in those documents using the Google Gemini API (`google-genai`).

## Project Structure

```text
.
├── pdfs/          # Put your .pdf files here
├── chroma_db/     # Persistent ChromaDB vector store (auto-created)
├── rag.py         # Indexing, retrieval, and Q&A CLI
└── .env           # Environment variables (GEMINI_API_KEY)
```

## How It Works

The pipeline in `rag.py` is divided into three stages:

1. **Incremental Indexing (`sync_pdfs`, `index_pdf`)**
   - Scans `pdfs/*.pdf` and checks existing `source` metadata in the `docs` ChromaDB collection so already-indexed PDFs are skipped on subsequent runs.
   - Extracts selectable text page by page using PyMuPDF (`pymupdf`). PDFs with no selectable text (such as scanned images without OCR) are skipped with a warning.
   - Splits each page into overlapping chunks (`size=800`, `overlap=150`) via `chunk_text`.
   - Generates embeddings with `gemini-embedding-001` in batches of `50` (`EMBED_BATCH_SIZE`) and stores each chunk in `./chroma_db` with `{"source": "<filename>", "page": <page_number>}` metadata.

2. **Retrieval (`retrieve`)**
   - Embeds the user question with `task_type="RETRIEVAL_QUERY"`.
   - Queries ChromaDB for the top `k=5` matching chunks along with their source and page metadata.

3. **Generation (`ask`)**
   - Builds a prompt containing the retrieved chunks labeled with `[Source: <filename>, page <page_number>]`.
   - Calls `gemini-3.5-flash-lite` to answer strictly from the provided context and cite the source file and page number.

## Setup

1. **Create and activate a virtual environment** (if you don't have `.venv` yet):
   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```sh
   pip install google-genai chromadb pymupdf python-dotenv
   ```

3. **Configure your API key** in `.env`:
   ```env
   GEMINI_API_KEY="your-api-key-here"
   ```

4. **Create the `pdfs/` folder and add your PDFs**:
   ```sh
   mkdir -p pdfs
   cp /path/to/your/books/*.pdf pdfs/
   ```
   > **Note:** Only PDFs with selectable text are indexed. Scanned PDFs require an OCR step beforehand.

## Usage

Run the interactive Q&A CLI:

```sh
.venv/bin/python rag.py
```

On startup, `rag.py` automatically indexes any new `.pdf` files in `pdfs/` and then prompts for questions in a loop (press Enter on an empty line to exit).

### Re-indexing

Because `sync_pdfs()` skips filenames already present in ChromaDB, if you replace a PDF with a modified version of the same name—or want to clear previous data—delete `chroma_db/` and run `rag.py` again:

```sh
rm -rf chroma_db
.venv/bin/python rag.py
```
