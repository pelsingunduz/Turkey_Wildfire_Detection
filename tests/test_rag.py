"""RAG katmanı testleri. Ağa çıkmaz: embedding'ler sahte bir istemciden gelir,
Chroma indeksi pytest'in geçici klasörüne kurulur."""

import json
from types import SimpleNamespace

import chromadb
import pytest

from src.agent import tools
from src.agent.tools import run_tool
from src.rag import ingest
from src.rag.ingest import build_index, chunk_pages, clean_text, split_text
from src.rag.retriever import search_documents

# Sahte embedding: her boyut bir anahtar kelimenin metinde kaç kez geçtiği.
# Gerçek embedding gibi "anlam" bilmez ama aynı kelimeleri paylaşan metinleri
# yakın bulur; aramanın doğru parçayı getirdiğini test etmeye yeter.
KEYWORDS = ["112", "bildir", "ceza", "kanun", "ekip", "dozer"]


def _fake_vector(text):
    text = text.lower()
    return [text.count(word) + 0.01 for word in KEYWORDS]


class FakeEmbeddingClient:
    def __init__(self):
        self.calls = 0
        self.embeddings = self  # client.embeddings.create(...) çağrısı için

    def create(self, model, input):
        self.calls += 1
        return SimpleNamespace(data=[SimpleNamespace(embedding=_fake_vector(t)) for t in input])


FAKE_PAGES = [
    {"source": "wwf_yangin_aninda.pdf", "page": 1, "text": "Yangını görünce hemen 112'ye bildir."},
    {"source": "orman_kanunu.pdf", "page": 35, "text": "Kanun: ormanda ateş yakmanın cezası hapis ve para cezasıdır."},
    {"source": "ogm_sondurme.pdf", "page": 7, "text": "Ekip lideri dozer ve ekip ihtiyacını bildirir. 112 ile koordine olur."},
]


@pytest.fixture
def index(tmp_path, monkeypatch):
    """Sahte sayfalarla geçici bir Chroma indeksi kurar."""
    monkeypatch.setattr(ingest, "load_all_docs", lambda docs_dir: FAKE_PAGES)
    client = FakeEmbeddingClient()
    collection = build_index(index_dir=tmp_path / "vs", client=client)
    return collection, client


# --- Parçalama ---

def test_clean_text_joins_hyphenated_words_and_trims_spaces():
    assert clean_text("orman yan- \n gın  oldu \n\n\n\nson") == "orman yangın oldu\n\nson"


def test_split_text_short_text_is_single_chunk():
    assert split_text("kısa metin") == ["kısa metin"]


def test_split_text_respects_size_and_overlap():
    text = " ".join(f"kelime{i}" for i in range(500))
    chunks = split_text(text, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:]):
        first_word = nxt.split()[0]
        assert first_word in prev.split()  # örtüşme var ve tam kelimeyle başlıyor


def test_chunk_pages_keeps_source_and_page():
    chunks = chunk_pages([{"source": "a.pdf", "page": 3, "text": "x " * 1000}])
    assert len(chunks) > 1
    assert chunks[0]["id"] == "a.pdf:p3:c0"
    assert {c["source"] for c in chunks} == {"a.pdf"}
    assert {c["page"] for c in chunks} == {3}
    assert len({c["id"] for c in chunks}) == len(chunks)  # id'ler benzersiz


# --- İndeks ve arama ---

# --- Madde bazlı parçalama (mevzuat) ---

LAW_PAGES = [
    {"source": "orman_kanunu.pdf", "page": 27, "text": "Kapak metni.\nMadde 76 – a) Ateş yakmak\nyasaktır."},
    {"source": "orman_kanunu.pdf", "page": 28, "text": "devamı burada.\nEk Madde 5 – Ek hüküm."},
    {"source": "orman_kanunu.pdf", "page": 36, "text": "Madde 110 – 76 ncı maddeye aykırı " + "ceza " * 400},
]


def test_law_is_split_at_article_headings_with_start_page():
    chunks = ingest.chunk_pages(LAW_PAGES)
    by_article = {c["article"]: c for c in chunks}
    assert set(by_article) == {"", "Madde 76", "Ek madde 5", "Madde 110"}
    # Madde 76 sayfa 27'de başlıyor; 28'deki devamı da aynı parçada
    assert by_article["Madde 76"]["page"] == 27
    assert "devamı burada" in by_article["Madde 76"]["text"]
    assert by_article["Ek madde 5"]["page"] == 28


def test_law_header_goes_to_embedding_but_not_to_stored_text():
    chunks = ingest.chunk_pages(LAW_PAGES)
    c76 = next(c for c in chunks if c["article"] == "Madde 76")
    assert c76["header"] == "Orman Kanunu (6831), Madde 76"
    assert ingest.embedding_input(c76).startswith("Orman Kanunu (6831), Madde 76:\n")
    assert c76["text"].startswith("Madde 76")  # LLM'e giden metin sade


def test_long_article_is_split_and_every_part_keeps_header():
    parts = [c for c in ingest.chunk_pages(LAW_PAGES) if c["article"] == "Madde 110"]
    assert len(parts) > 1
    assert all(p["header"] == "Orman Kanunu (6831), Madde 110" for p in parts)
    assert all(p["page"] == 36 for p in parts)
    assert len({p["id"] for p in parts}) == len(parts)


def test_non_law_documents_are_still_split_by_page():
    chunks = ingest.chunk_pages([{"source": "wwf_yangin_aninda.pdf", "page": 1, "text": "Madde 3 – 112'yi ara."}])
    assert chunks[0]["id"] == "wwf_yangin_aninda.pdf:p1:c0" and chunks[0]["article"] == ""


def test_build_index_stores_all_chunks_with_category(index):
    collection, client = index
    assert collection.count() == 3
    # Mevzuat dokümanı madde bazlı bölünür; bu sahte sayfada madde başlığı yok,
    # o yüzden tek "giriş" bölümü olur (a0) ve article boştur.
    meta = collection.get(ids=["orman_kanunu.pdf:a0:c0"])["metadatas"][0]
    assert meta == {"source": "orman_kanunu.pdf", "page": 35, "category": "mevzuat", "article": ""}
    meta = collection.get(ids=["wwf_yangin_aninda.pdf:p1:c0"])["metadatas"][0]
    assert meta["article"] == ""


def test_build_index_rebuild_does_not_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "load_all_docs", lambda docs_dir: FAKE_PAGES)
    build_index(index_dir=tmp_path / "vs", client=FakeEmbeddingClient())
    collection = build_index(index_dir=tmp_path / "vs", client=FakeEmbeddingClient())
    assert collection.count() == 3


def test_build_index_rejects_unknown_document_before_embedding(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "load_all_docs", lambda docs_dir: [{"source": "yeni.pdf", "page": 1, "text": "a"}])
    client = FakeEmbeddingClient()
    with pytest.raises(ValueError, match="yeni.pdf"):
        build_index(index_dir=tmp_path / "vs", client=client)
    assert client.calls == 0  # para harcanmadan durdu


def test_search_returns_closest_chunk_first(index):
    collection, client = index
    hits = search_documents("ateş yakmanın cezası ne, kanun ne diyor?", client=client, collection=collection)
    assert hits[0]["source"] == "orman_kanunu.pdf"
    assert hits[0]["page"] == 35
    assert set(hits[0]) == {"source", "page", "category", "article", "text", "distance"}


def test_search_category_filter(index):
    collection, client = index
    # 112 hem halk hem profesyonel dokümanda geçiyor; filtre sadece halkı bırakmalı
    hits = search_documents("112'ye nasıl bildiririm?", category="halk", client=client, collection=collection)
    assert [h["source"] for h in hits] == ["wwf_yangin_aninda.pdf"]


def test_search_invalid_category_raises(index):
    collection, client = index
    with pytest.raises(ValueError, match="Geçersiz kategori"):
        search_documents("soru", category="yanlis", client=client, collection=collection)


# --- Agent aracı ---

def test_search_guidance_tool_hides_distance(monkeypatch):
    fake_hits = [
        {"source": "a.pdf", "page": 1, "category": "halk", "article": "", "text": "metin", "distance": 0.4},
        {"source": "k.pdf", "page": 36, "category": "mevzuat", "article": "Madde 110", "text": "ceza", "distance": 0.5},
    ]
    monkeypatch.setattr(tools, "search_documents", lambda query, category=None: fake_hits)
    result = json.loads(run_tool("search_guidance", '{"query": "ne yapmalıyım", "category": "halk"}'))
    # mesafe gizlenir; article sadece mevzuat sonuçlarında (boşsa hiç eklenmez)
    assert result == [
        {"source": "a.pdf", "page": 1, "text": "metin"},
        {"source": "k.pdf", "page": 36, "article": "Madde 110", "text": "ceza"},
    ]


def test_search_guidance_tool_returns_error_json_for_bad_category(index, monkeypatch):
    collection, client = index
    monkeypatch.setattr(
        tools, "search_documents",
        lambda query, category=None: search_documents(query, category, client=client, collection=collection),
    )
    result = json.loads(run_tool("search_guidance", '{"query": "soru", "category": "yanlis"}'))
    assert "Geçersiz kategori" in result["error"]
