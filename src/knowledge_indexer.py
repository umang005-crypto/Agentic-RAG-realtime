"""src/knowledge_indexer.py — builds and caches a FAISS index from local files."""

import hashlib
import os
import pickle
from pathlib import Path
from typing import Optional

from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Use /tmp on Vercel (read-only fs elsewhere), local path otherwise
if os.getenv("VERCEL"):
    INDEX_DIR = Path("/tmp/knowledge_base/index")
else:
    INDEX_DIR = Path("data/knowledge_base/index")
INDEX_DIR.mkdir(parents=True, exist_ok=True)

_EMBEDDINGS = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Lazily initialize the embedding model (cached)."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMBEDDINGS


def _fingerprint(kb_dir: Path) -> str:
    """Compute a hash of all source files to detect changes."""
    hasher = hashlib.md5()
    for path in sorted(kb_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf"}:
            try:
                stat = path.stat()
                hasher.update(path.read_bytes())
                hasher.update(str(stat.st_mtime_ns).encode())
            except Exception:
                pass
    return hasher.hexdigest()[:16]


def _load_documents(kb_dir: Path):
    """Load and split documents from the knowledge base directory."""
    from langchain_community.document_loaders import (
        TextLoader,
        PyPDFLoader,
        UnstructuredMarkdownLoader,
    )

    docs = []
    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".txt":
                loader = TextLoader(str(path), encoding="utf-8")
            elif suffix == ".md":
                loader = UnstructuredMarkdownLoader(str(path))
            elif suffix == ".pdf":
                loader = PyPDFLoader(str(path))
            else:
                continue
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = path.name
            docs.extend(loaded)
        except Exception as e:
            print(f"⚠️  Failed to load {path}: {e}")
    return docs


def index_knowledge_base(kb_dir: str, force: bool = False) -> Optional[FAISS]:
    """
    Build or load a FAISS index from the knowledge base directory.
    Returns None if no documents are found.
    """
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        print(f"⚠️  Knowledge base directory not found: {kb_dir}")
        return None

    fp = _fingerprint(kb_path)
    index_path = INDEX_DIR / f"faiss_{fp}"
    meta_path = INDEX_DIR / f"faiss_{fp}.meta"

    # Reuse existing index if fingerprint matches and not forced
    if not force and index_path.exists() and meta_path.exists():
        try:
            with open(meta_path, "rb") as f:
                saved_fp = pickle.load(f)
            if saved_fp == fp:
                print(f"♻️  Loading cached index: {index_path.name}")
                return FAISS.load_local(
                    str(index_path), _get_embeddings(), allow_dangerous_deserialization=True
                )
        except Exception:
            pass  # fall through to rebuild

    # Build new index
    print(f"🔨 Building new index for {kb_dir}...")
    docs = _load_documents(kb_path)
    if not docs:
        print("⚠️  No documents found in knowledge base.")
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"   {len(docs)} documents → {len(chunks)} chunks")

    vector_store = FAISS.from_documents(chunks, _get_embeddings())

    # Save index and fingerprint
    vector_store.save_local(str(index_path))
    with open(meta_path, "wb") as f:
        pickle.dump(fp, f)

    # Clean up old indexes (keep latest 3)
    all_indexes = sorted(INDEX_DIR.glob("faiss_*"))
    for old in all_indexes[:-3]:
        try:
            old.unlink()
            old.with_suffix(".meta").unlink(missing_ok=True)
        except Exception:
            pass

    return vector_store