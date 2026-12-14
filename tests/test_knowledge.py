import pytest

from support_assist.config_files import ConfigError
from support_assist.knowledge import ChromaConfig, ChromaVectorStore, KnowledgeBase, load_documents
from support_assist.knowledge.ingest import chunk_text
from support_assist.knowledge.keyword import BM25Index
from support_assist.models import Document
from tests.conftest import FakeEmbedder


def test_bm25_ranks_relevant_document_first(documents):
    scores = BM25Index(documents).scores("late fee grace period")
    assert max(scores, key=scores.get) == "POL-001"


def test_bm25_zero_for_unrelated_query(documents):
    assert all(s == 0 for s in BM25Index(documents).scores("quantum chromodynamics").values())


def test_vector_store_cosine_similarity_for_identical_text(documents):
    store = ChromaVectorStore(FakeEmbedder(), ChromaConfig(), "fake")
    store.upsert(documents)
    doc = documents[0]
    top_id, similarity = store.search(f"{doc.title}. {doc.text}", 1)[0]
    assert top_id == doc.id and similarity > 0.99
    assert store.count() == len(documents)


def test_hybrid_search_returns_expected_documents(kb):
    assert kb.search("What is the policy for a late payment?")[0].document.id == "POL-001"
    assert kb.search("How do I report a power outage?")[0].document.id == "FAQ-005"
    assert kb.search("Can I set up a payment plan?")[0].document.id == "POL-003"


def test_out_of_scope_query_returns_nothing(kb):
    assert kb.search("who won the world cup") == []


def test_add_and_delete_documents_update_search(kb):
    new = Document("TST-001", "Pet Policy", "Pets are welcome at every BrightGrid showroom.")
    before = kb.count()
    kb.add_documents([new])
    assert kb.count() == before + 1
    assert kb.search("are pets welcome at the showroom")[0].document.id == "TST-001"
    assert kb.delete_documents(["TST-001", "missing"]) == 1
    assert kb.count() == before


def test_upsert_updates_existing_document(kb):
    kb.add_documents([Document("POL-001", "Late Payment Policy", "The late fee is now 3%.")])
    assert "3%" in kb.search("late payment fee")[0].document.text


def test_list_documents_paginates(kb):
    total, page = kb.list_documents(limit=5, offset=0)
    assert total == kb.count() and len(page) == 5
    assert [d.id for d in page] == sorted(d.id for d in page)


def test_changes_made_by_another_process_are_picked_up(documents):
    config = ChromaConfig(mode="memory")
    store = ChromaVectorStore(FakeEmbedder(), config, "fake")
    kb = KnowledgeBase(store)
    assert kb.count() == 0
    store.upsert(documents)  # a different writer (for example `support-assist ingest`)
    assert kb.count() == len(documents)


def test_persistent_mode_survives_restart(tmp_path, documents):
    config = ChromaConfig(mode="persistent", path=str(tmp_path / "db"), collection="persist_test")
    ChromaVectorStore(FakeEmbedder(), config, "fake").upsert(documents)
    reopened = KnowledgeBase(ChromaVectorStore(FakeEmbedder(), config, "fake"))
    assert reopened.count() == len(documents)
    assert reopened.search("late payment policy")[0].document.id == "POL-001"


def test_embedding_model_mismatch_is_rejected(tmp_path):
    config = ChromaConfig(mode="persistent", path=str(tmp_path / "db2"), collection="mismatch")
    ChromaVectorStore(FakeEmbedder(), config, "model-a")
    with pytest.raises(ConfigError, match="model-a"):
        ChromaVectorStore(FakeEmbedder(), config, "model-b")


def test_unreachable_chroma_server_gives_clear_error():
    config = ChromaConfig(mode="http", host="127.0.0.1", port=1)
    with pytest.raises(ConfigError, match="127.0.0.1:1"):
        ChromaVectorStore(FakeEmbedder(), config, "fake")


def test_chunk_text_splits_long_text():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, max_chars=500, overlap=50)
    assert len(chunks) > 3 and all(len(c) <= 1100 for c in chunks)
    assert chunk_text("short text") == ["short text"]


def test_load_documents_from_folder_and_json(tmp_path):
    (tmp_path / "refund-policy.md").write_text("# Refund Policy\n\nRefunds take 10 days.\n")
    (tmp_path / "notes.txt").write_text("Plain text note about meters.")
    (tmp_path / "extra.json").write_text('[{"id": "X-1", "title": "T", "text": "Body"}]')
    docs = load_documents(tmp_path)
    ids = {d.id for d in docs}
    assert {"X-1", "refund-policy-001", "notes-001"} <= ids
    assert next(d for d in docs if d.id == "refund-policy-001").title == "Refund Policy"


def test_load_documents_errors(tmp_path):
    with pytest.raises(ConfigError):
        load_documents(tmp_path / "missing")
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}')
    with pytest.raises(ConfigError):
        load_documents(bad)
