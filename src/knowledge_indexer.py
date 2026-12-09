"""src/knowledge_indexer.py — builds and caches a lightweight vector index from local files."""

import hashlib
import json
import logging
import math
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Optional override (used by tests); otherwise resolved lazily so imports work on read-only fs.
INDEX_DIR: Optional[Path] = None

_SKIP_DIRS = {"index", ".faiss_index"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _get_index_dir() -> Path:
    """Return writable directory for cached knowledge-base indexes."""
    if INDEX_DIR is not None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        return INDEX_DIR

    if os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
        target = Path("/tmp/knowledge_base/index")
    else:
        target = Path("data/knowledge_base/index")
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / ".write_test"
            probe.touch()
            probe.unlink()
            return target
        except OSError:
            target = Path("/tmp/knowledge_base/index")

    target.mkdir(parents=True, exist_ok=True)
    return target


def _env_key(name: str) -> Optional[str]:
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("your_") or value.lower().endswith("_here"):
        return None
    return value


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _normalize_dense(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def _cosine_to_l2_distance(cos_sim: float) -> float:
    """Convert cosine similarity in [-1, 1] to unit-vector Euclidean distance in [0, 2]."""
    return math.sqrt(max(0.0, 2.0 * (1.0 - max(-1.0, min(1.0, cos_sim)))))


class LocalVectorStore:
    """Zero-dependency pure-Python vector store supporting dense embeddings and TF-IDF."""

    def __init__(
        self,
        mode: str,
        documents: List[Document],
        vectors: Optional[List[List[float]]] = None,
        idf: Optional[Dict[str, float]] = None,
        doc_tf_vecs: Optional[List[Dict[str, float]]] = None,
        embeddings_client: Any = None,
    ) -> None:
        self.mode = mode
        self.documents = documents
        self.vectors = vectors or []
        self.idf = idf or {}
        self.doc_tf_vecs = doc_tf_vecs or []
        self.embeddings_client = embeddings_client

    @classmethod
    def from_documents(
        cls,
        documents: List[Document],
        mode: str = "tfidf",
        embeddings_client: Any = None,
    ) -> "LocalVectorStore":
        if mode != "tfidf" and embeddings_client is not None:
            try:
                texts = [d.page_content for d in documents]
                raw_vecs = embeddings_client.embed_documents(texts)
                norm_vecs = [_normalize_dense([float(x) for x in v]) for v in raw_vecs]
                return cls(
                    mode=mode,
                    documents=documents,
                    vectors=norm_vecs,
                    embeddings_client=embeddings_client,
                )
            except Exception as exc:
                logger.warning("API embeddings failed (%s); falling back to TF-IDF index.", exc)

        # Pure-Python TF-IDF fallback (zero external dependencies)
        n_docs = len(documents)
        doc_tokens = [_tokenize(d.page_content) for d in documents]
        df: Counter[str] = Counter()
        for tokens in doc_tokens:
            df.update(set(tokens))

        idf = {
            term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for term, freq in df.items()
        }

        doc_tf_vecs: List[Dict[str, float]] = []
        for tokens in doc_tokens:
            tf = Counter(tokens)
            vec = {
                term: (1.0 + math.log(count)) * idf[term]
                for term, count in tf.items()
                if term in idf
            }
            norm = math.sqrt(sum(w * w for w in vec.values()))
            if norm > 0.0:
                vec = {t: w / norm for t, w in vec.items()}
            doc_tf_vecs.append(vec)

        return cls(
            mode="tfidf",
            documents=documents,
            idf=idf,
            doc_tf_vecs=doc_tf_vecs,
        )

    def similarity_search_with_score(
        self, query: str, k: int = 4
    ) -> List[Tuple[Document, float]]:
        """Return top-k (Document, distance) pairs sorted by ascending distance."""
        if not self.documents:
            return []

        scored: List[Tuple[Document, float]] = []

        if self.mode != "tfidf" and self.embeddings_client is not None and self.vectors:
            try:
                q_vec = _normalize_dense(
                    [float(x) for x in self.embeddings_client.embed_query(query)]
                )
                for doc, d_vec in zip(self.documents, self.vectors):
                    cos_sim = sum(a * b for a, b in zip(q_vec, d_vec))
                    scored.append((doc, _cosine_to_l2_distance(cos_sim)))
                scored.sort(key=lambda pair: pair[1])
                return scored[:k]
            except Exception as exc:
                logger.warning("Query embedding failed: %s", type(exc).__name__)
                raise RuntimeError("Query embedding failed") from exc

        # TF-IDF search
        q_tokens = _tokenize(query)
        q_tf = Counter(q_tokens)
        q_vec = {
            term: (1.0 + math.log(count)) * self.idf[term]
            for term, count in q_tf.items()
            if term in self.idf
        }
        q_norm = math.sqrt(sum(w * w for w in q_vec.values()))
        if q_norm == 0.0:
            return [(doc, 2.0) for doc in self.documents[:k]]
        q_vec = {t: w / q_norm for t, w in q_vec.items()}

        for idx, doc in enumerate(self.documents):
            d_vec = self.doc_tf_vecs[idx] if idx < len(self.doc_tf_vecs) else {}
            if not d_vec:
                # Fallback lexical overlap if dense cache was loaded without embeddings client
                doc_terms = set(_tokenize(doc.page_content))
                overlap = len(set(q_tokens) & doc_terms)
                cos_sim = overlap / max(1.0, math.sqrt(len(q_tokens) * max(1, len(doc_terms))))
            else:
                cos_sim = sum(weight * d_vec.get(term, 0.0) for term, weight in q_vec.items())

            dist = 2.0 if cos_sim <= 0.02 else _cosine_to_l2_distance(cos_sim)
            scored.append((doc, dist))

        scored.sort(key=lambda pair: pair[1])
        return scored[:k]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "documents": [
                {"page_content": d.page_content, "metadata": d.metadata}
                for d in self.documents
            ],
            "vectors": self.vectors,
            "idf": self.idf,
            "doc_tf_vecs": self.doc_tf_vecs,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], embeddings_client: Any = None) -> "LocalVectorStore":
        docs = [
            Document(page_content=d["page_content"], metadata=d.get("metadata", {}))
            for d in data.get("documents", [])
        ]
        return cls(
            mode=data.get("mode", "tfidf"),
            documents=docs,
            vectors=data.get("vectors", []),
            idf=data.get("idf", {}),
            doc_tf_vecs=data.get("doc_tf_vecs", []),
            embeddings_client=embeddings_client,
        )


def _get_embeddings_client() -> Tuple[str, Any]:
    """Select lightweight API embeddings when configured; otherwise use pure-Python TF-IDF."""
    openai_key = _env_key("OPENAI_API_KEY")
    if openai_key:
        try:
            from langchain_openai import OpenAIEmbeddings
            return "openai", OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_key)
        except Exception as exc:
            logger.warning("OpenAIEmbeddings unavailable: %s", exc)

    gemini_key = _env_key("GEMINI_API_KEY")
    gemini_embed_model = os.getenv("GEMINI_EMBEDDING_MODEL", "").strip()
    if gemini_key and gemini_embed_model:
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            return "gemini", GoogleGenerativeAIEmbeddings(
                model=gemini_embed_model, google_api_key=gemini_key
            )
        except Exception as exc:
            logger.warning("GoogleGenerativeAIEmbeddings unavailable: %s", type(exc).__name__)

    together_key = _env_key("TOGETHER_API_KEY")
    if together_key:
        try:
            from langchain_openai import OpenAIEmbeddings
            return "together", OpenAIEmbeddings(
                model="togethercomputer/m2-bert-80M-8k-retrieval",
                api_key=together_key,
                base_url="https://api.together.xyz/v1",
            )
        except Exception as exc:
            logger.warning("Together embeddings unavailable: %s", exc)

    return "tfidf", None


def _is_skipped_path(path: Path) -> bool:
    return any(part in _SKIP_DIRS for part in path.parts)


def _fingerprint(kb_dir: Path, mode: str) -> str:
    """Compute a hash of all source files and index mode to detect changes."""
    hasher = hashlib.md5()
    hasher.update(f"v2|{mode}|800|120|{os.getenv('GEMINI_EMBEDDING_MODEL', '')}".encode("utf-8"))
    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file() or _is_skipped_path(path):
            continue
        if path.suffix.lower() in {".txt", ".md", ".pdf"}:
            try:
                stat = path.stat()
                hasher.update(str(path.relative_to(kb_dir)).encode("utf-8"))
                hasher.update(path.read_bytes())
                hasher.update(str(stat.st_mtime_ns).encode("utf-8"))
            except Exception:
                pass
    return hasher.hexdigest()[:16]


def _load_documents(kb_dir: Path) -> List[Document]:
    """Load documents (.txt, .md, .pdf) from the knowledge base directory."""
    docs: List[Document] = []
    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file() or _is_skipped_path(path):
            continue
        suffix = path.suffix.lower()
        try:
            if suffix in {".txt", ".md"}:
                text = path.read_text(encoding="utf-8")
                if text.strip():
                    docs.append(Document(page_content=text, metadata={"source": path.name}))
            elif suffix == ".pdf":
                from pypdf import PdfReader
                reader = PdfReader(str(path))
                for page_idx, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        docs.append(
                            Document(
                                page_content=text,
                                metadata={"source": path.name, "page": page_idx},
                            )
                        )
        except Exception as exc:
            print(f"⚠️  Failed to load {path}: {exc}")
    return docs


def search_knowledge_base(
    query: str, vector_store: LocalVectorStore, k: int = 4
) -> List[Tuple[Document, float]]:
    """Query the vector store and return (Document, distance) tuples."""
    return vector_store.similarity_search_with_score(query, k=k)


def index_knowledge_base(kb_dir: str, force: bool = False) -> Optional[LocalVectorStore]:
    """Build or load a cached knowledge-base index. Returns None if no documents exist."""
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        print(f"⚠️  Knowledge base directory not found: {kb_dir}")
        return None

    mode, embeddings_client = _get_embeddings_client()
    index_dir = _get_index_dir()
    fp = _fingerprint(kb_path, mode)
    index_path = index_dir / f"index_{fp}.json"
    meta_path = index_dir / f"index_{fp}.meta"

    if not force and index_path.exists() and meta_path.exists():
        try:
            saved_fp = meta_path.read_text(encoding="utf-8").strip()
            if saved_fp == fp:
                data = json.loads(index_path.read_text(encoding="utf-8"))
                print(f"♻️  Loading cached index ({data.get('mode', 'tfidf')}): {index_path.name}")
                return LocalVectorStore.from_dict(data, embeddings_client=embeddings_client)
        except Exception:
            pass  # fall through to rebuild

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

    vector_store = LocalVectorStore.from_documents(
        chunks, mode=mode, embeddings_client=embeddings_client
    )

    index_path.write_text(json.dumps(vector_store.to_dict()), encoding="utf-8")
    meta_path.write_text(fp, encoding="utf-8")

    # Clean up old JSON indexes (keep latest 3)
    old_indexes = sorted(index_dir.glob("index_*.json"), key=lambda p: p.stat().st_mtime)
    for old in old_indexes[:-3]:
        try:
            old.unlink(missing_ok=True)
            old.with_suffix(".meta").unlink(missing_ok=True)
        except Exception:
            pass

    # Clean up any legacy FAISS directories if > 3
    old_dirs = sorted(
        [p for p in index_dir.glob("faiss_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    for old_dir in old_dirs[:-3]:
        try:
            shutil.rmtree(old_dir)
            old_dir.with_suffix(".meta").unlink(missing_ok=True)
        except Exception:
            pass

    return vector_store
