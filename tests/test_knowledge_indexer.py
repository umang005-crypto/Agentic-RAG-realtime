"""Tests for src/knowledge_indexer.py."""

from pathlib import Path

from src import knowledge_indexer


def test_index_and_search_roundtrip(tmp_path, monkeypatch):
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "strategy.txt").write_text(
        "Acme Corp capped GPU compute budget at 1.2 million dollars for AI infrastructure.",
        encoding="utf-8",
    )
    (kb_dir / "notes.md").write_text(
        "# Cooking\nBanana bread requires ripe bananas and flour.",
        encoding="utf-8",
    )
    # Files inside index/ or .faiss_index/ must be ignored
    ignored_dir = kb_dir / "index"
    ignored_dir.mkdir()
    (ignored_dir / "ignored.txt").write_text("SECRET_IGNORED_TOKEN", encoding="utf-8")

    index_dir = tmp_path / "idx"
    monkeypatch.setattr(knowledge_indexer, "INDEX_DIR", index_dir)
    for k in ("OPENAI_API_KEY", "GEMINI_API_KEY", "TOGETHER_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    vs = knowledge_indexer.index_knowledge_base(str(kb_dir))
    assert vs is not None
    assert vs.mode == "tfidf"

    hits = knowledge_indexer.search_knowledge_base("GPU compute budget", vs, k=2)
    assert hits
    top_doc, top_score = hits[0]
    assert "1.2 million dollars" in top_doc.page_content
    assert top_doc.metadata["source"] == "strategy.txt"
    assert top_score < 1.6

    # Unrelated query should exceed max_distance cutoff (2.0)
    unrelated = knowledge_indexer.search_knowledge_base("quantum astrophysics", vs, k=2)
    assert all(score > 1.6 for _, score in unrelated)

    # Ignored directory content must not appear
    secret_hits = knowledge_indexer.search_knowledge_base("SECRET_IGNORED_TOKEN", vs, k=4)
    assert all("SECRET_IGNORED_TOKEN" not in doc.page_content for doc, _ in secret_hits)


def test_fingerprint_cache_and_cleanup(tmp_path, monkeypatch):
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    doc_file = kb_dir / "doc.txt"
    doc_file.write_text("Initial policy document about security reviews.", encoding="utf-8")

    index_dir = tmp_path / "idx"
    monkeypatch.setattr(knowledge_indexer, "INDEX_DIR", index_dir)
    for k in ("OPENAI_API_KEY", "GEMINI_API_KEY", "TOGETHER_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    # Build 4 distinct cached indexes to exercise cleanup (keep latest 3)
    for i in range(4):
        doc_file.write_text(f"Version {i} policy document about security reviews.", encoding="utf-8")
        vs = knowledge_indexer.index_knowledge_base(str(kb_dir))
        assert vs is not None

    json_files = list(index_dir.glob("index_*.json"))
    assert len(json_files) <= 3

    # Re-loading without changes hits cache
    cached_vs = knowledge_indexer.index_knowledge_base(str(kb_dir))
    assert cached_vs is not None
    assert "Version 3" in cached_vs.documents[0].page_content


def test_vercel_uses_tmp_index_dir(monkeypatch):
    monkeypatch.setattr(knowledge_indexer, "INDEX_DIR", None)
    monkeypatch.setenv("VERCEL", "1")
    resolved = knowledge_indexer._get_index_dir()
    assert str(resolved).startswith("/tmp/")
