"""RAG indeksleme: data/docs/ içindeki PDF'leri okur, parçalar, embedding'e
çevirir ve Chroma'ya yazar.

Çalıştırma (repo kökünden):  python -m src.rag.ingest
"""
import re
import shutil
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

DOCS_DIR = Path("data/docs")
INDEX_DIR = Path("data/vectorstore")       # Chroma'nın diske yazdığı klasör
COLLECTION = "wildfire_docs"
EMBED_MODEL = "text-embedding-3-small"
EMBED_BATCH_SIZE = 100                     # tek istekte kaç parça gönderilir

# Her dokümanın kime yazıldığı. Arama bu etiketle daraltılabiliyor: vatandaş
# sorusunda itfaiyeci talimatları değil, halka yönelik rehberler gelsin diye.
DOC_CATEGORIES = {
    "wwf_yangin_aninda.pdf": "halk",
    "hacettepe_halk.pdf": "halk",
    "csgb_rehber.pdf": "profesyonel",
    "ogm_sondurme.pdf": "profesyonel",
    "orman_kanunu.pdf": "mevzuat",
    "yangin_yonetmelik.pdf": "mevzuat",
    "mgm_orman_yangin.pdf": "bilimsel",
}
CATEGORIES = ("halk", "profesyonel", "mevzuat", "bilimsel")
CHUNK_SIZE = 800     # bir parçanın en fazla karakter sayısı
CHUNK_OVERLAP = 100  # ardışık iki parçanın ortak karakter sayısı


def clean_text(text):
    """PDF'ten gelen metindeki gereksiz boşlukları ve satır kırılımlarını düzeltir."""
    text = text.replace("\x00", "")
    text = re.sub(r" *\n *", "\n", text)     # satır başı/sonundaki boşluklar
    text = re.sub(r"-\n(\w)", r"\1", text)  # satır sonunda bölünmüş kelime: "yan-\ngın" -> "yangın"
    text = re.sub(r"[ \t]+", " ", text)     # çoklu boşluk -> tek boşluk
    text = re.sub(r"\n{3,}", "\n\n", text)  # 3+ boş satır -> tek paragraf arası
    return text.strip()


def load_pdf_pages(path):
    """Bir PDF'i sayfa sayfa okur, her sayfa için {"source", "page", "text"} döner.

    Sayfa numarası 1'den başlar, PDF okuyucudaki numarayla aynı olsun diye.
    Metni olmayan sayfalar (boş ya da sadece resim) atlanır.
    """
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append({"source": Path(path).name, "page": i, "text": text})
    return pages


def load_all_docs(docs_dir=DOCS_DIR):
    """Klasördeki tüm PDF'lerin sayfalarını tek listede döner."""
    pages = []
    for path in sorted(Path(docs_dir).glob("*.pdf")):
        pages.extend(load_pdf_pages(path))
    return pages


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Metni en fazla `size` karakterlik, `overlap` kadar örtüşen parçalara böler.

    Kelimeyi ortasından kesmemek için kesim noktası geriye doğru en yakın
    boşluğa çekilir.
    """
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if cut > start + size // 2:  # çok geriye düşmesin, parça yarıdan kısa kalmasın
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
        # örtüşme de kelime ortasından başlamasın: bir sonraki boşluğa ilerle
        next_space = text.find(" ", start, end)
        if next_space != -1:
            start = next_space + 1
    return [c for c in chunks if c]


def chunk_pages(pages):
    """Sayfaları parçalara böler. Her parça kaynağını ve sayfasını taşır.

    id ("dosya:pSayfa:cSıra") her parça için benzersizdir; Chroma bunu
    anahtar olarak istiyor, bize de bir sonucun nereden geldiğini gösteriyor.
    """
    chunks = []
    for p in pages:
        for j, text in enumerate(split_text(p["text"])):
            chunks.append({
                "id": f"{p['source']}:p{p['page']}:c{j}",
                "source": p["source"],
                "page": p["page"],
                "text": text,
            })
    return chunks


def embed_texts(texts, client=None, model=EMBED_MODEL):
    """Metin listesini embedding vektörlerine çevirir (aynı sırayla).

    OpenAI tek istekte çok sayıda metin kabul ediyor; 517 parçayı tek tek
    göndermek yerine 100'lük gruplarla ~6 istekte bitiriyoruz.
    """
    client = client or OpenAI()
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def build_index(docs_dir=DOCS_DIR, index_dir=INDEX_DIR, client=None):
    """Tüm dokümanları parçalayıp embedding'leriyle birlikte Chroma'ya yazar.

    Koleksiyon her seferinde sıfırdan kurulur: bir PDF silinir ya da
    değişirse eski parçaları indekste kalmasın.
    """
    chunks = chunk_pages(load_all_docs(docs_dir))
    unknown = sorted({c["source"] for c in chunks} - DOC_CATEGORIES.keys())
    if unknown:
        raise ValueError(f"DOC_CATEGORIES içinde olmayan doküman(lar): {unknown}")
    vectors = embed_texts([c["text"] for c in chunks], client=client)

    db = chromadb.PersistentClient(path=str(index_dir))
    try:
        db.delete_collection(COLLECTION)
    except Exception:
        pass  # ilk çalıştırmada silinecek koleksiyon yok
    collection = db.create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine"},  # benzerlik ölçüsü: kosinüs
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[
            {"source": c["source"], "page": c["page"], "category": DOC_CATEGORIES[c["source"]]}
            for c in chunks
        ],
    )
    return collection


if __name__ == "__main__":
    load_dotenv()  # OPENAI_API_KEY .env dosyasından gelir

    # Eski indeks klasörünü komple siliyoruz. build_index sadece koleksiyonu
    # siliyor, ama Chroma eski koleksiyonun vektör dosyalarını diskte bırakıyor
    # ve klasör her yeniden kurulumda büyüyor. Bunu build_index'in içinde
    # yapamıyoruz: aynı Python sürecinde açık bir Chroma istemcisi varken
    # klasörü silmek onu bozuyor (testler bunu yakaladı).
    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    collection = build_index()
    print(f"İndeks hazır: {collection.count()} parça -> {INDEX_DIR}/")

    # Hızlı kontrol: örnek bir soruya en yakın 3 parça hangileri?
    question = "Ormanda yangın görürsem ne yapmalıyım?"
    query_vector = embed_texts([question])[0]
    result = collection.query(query_embeddings=[query_vector], n_results=3)
    print(f"\nSoru: {question}")
    for chunk_id, distance, text in zip(result["ids"][0], result["distances"][0], result["documents"][0]):
        print(f"\n[{chunk_id}] uzaklık={distance:.3f}")
        print(text[:300])
