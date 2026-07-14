"""
ingest.py – Loads documents from knowledge/, chunks, embeds, and persists to ChromaDB.
"""
import os
import datetime
from typing import Dict, Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from utils.chunker import chunk_document
from logging_config import setup_logger

logger = setup_logger(__name__)

KNOWLEDGE_DIR = "knowledge"
STORAGE_DIR   = "storage"


def _get_loader(file_path: str):
    """Return the appropriate LangChain document loader for the given file."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path)
    elif ext == ".md":
        return UnstructuredMarkdownLoader(file_path)
    else:
        return TextLoader(file_path, autodetect_encoding=True)


def main() -> Dict[str, Any]:
    """
    Walk knowledge/, load every .pdf/.md/.txt file, attach metadata,
    chunk with type-aware splitter, embed with HuggingFace, and persist to ChromaDB.
    Returns a dict: {"docs": int, "chunks": int}
    """
    if not os.path.exists(KNOWLEDGE_DIR):
        logger.info("knowledge/ directory not found — creating it.")
        os.makedirs(KNOWLEDGE_DIR, exist_ok=True)

    logger.info("Starting ingestion…")
    raw_docs = []

    for root, _, files in os.walk(KNOWLEDGE_DIR):
        for fname in files:
            path = os.path.join(root, fname)
            ext  = os.path.splitext(path)[1].lower()
            if ext not in {".pdf", ".md", ".txt"}:
                continue
            try:
                loader = _get_loader(path)
                docs   = loader.load()
                mtime  = datetime.datetime.fromtimestamp(os.path.getmtime(path)).isoformat()
                for d in docs:
                    d.metadata.update({"source": path, "type": ext, "last_modified": mtime})
                raw_docs.extend(docs)
                logger.info(f"Loaded: {path} ({len(docs)} page(s))")
            except Exception as exc:
                logger.error(f"Failed to load {path}: {exc}")

    if not raw_docs:
        logger.warning("No documents found in knowledge/. Add .pdf, .md, or .txt files and re-index.")
        return {"docs": 0, "chunks": 0}

    logger.info(f"Total documents loaded: {len(raw_docs)}")

    chunks = []
    for doc in raw_docs:
        chunks.extend(chunk_document(doc))

    logger.info(f"Total chunks created: {len(chunks)}")

    logger.info("Initialising HuggingFace embeddings (all-MiniLM-L6-v2)…")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    logger.info("Persisting to ChromaDB…")
    os.makedirs(STORAGE_DIR, exist_ok=True)
    db = Chroma.from_documents(chunks, embeddings, persist_directory=STORAGE_DIR)

    print(f"\n✅ Ingestion complete — {len(raw_docs)} document(s), {len(chunks)} chunk(s) stored.\n")
    return {"docs": len(raw_docs), "chunks": len(chunks)}


if __name__ == "__main__":
    main()
