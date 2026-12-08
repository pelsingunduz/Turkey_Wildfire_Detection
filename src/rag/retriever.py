"""RAG arama: bir soruya anlamca en yakın doküman parçalarını getirir.

Deneme (repo kökünden):
    python -m src.rag.retriever "Ormanda yangın görürsem ne yapmalıyım?" halk
"""
from functools import lru_cache

import chromadb

from src.rag.ingest import CATEGORIES, COLLECTION, INDEX_DIR, embed_texts

DEFAULT_K = 4  # kaç parça getirilir


@lru_cache(maxsize=1)
def _collection():
    """Chroma koleksiyonunu bir kez açar, sonraki çağrılarda aynısını kullanır."""
    return chromadb.PersistentClient(path=str(INDEX_DIR)).get_collection(COLLECTION)


def search_documents(query, category=None, k=DEFAULT_K, client=None, collection=None):
    """Soruya en yakın k parçayı döner, en yakından uzağa.

    category verilirse sadece o kitleye yazılmış dokümanlarda arar
    ("halk", "profesyonel", "mevzuat", "bilimsel"). client ve collection
    testlerde sahte nesne vermek için.

    Her sonuç: {"source", "page", "category", "article", "text", "distance"}.
    article: mevzuatta madde adı ("Madde 110"), diğer dokümanlarda "".
    distance 0'a ne kadar yakınsa parça soruya o kadar benzer.
    """
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"Geçersiz kategori: {category!r}. Seçenekler: {CATEGORIES}")

    collection = collection or _collection()
    query_vector = embed_texts([query], client=client)[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        where={"category": category} if category else None,
    )

    hits = []
    for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        hits.append({
            "source": meta["source"],
            "page": meta["page"],
            "category": meta["category"],
            "article": meta.get("article", ""),  # eski index'lerde alan yok
            "text": text,
            "distance": round(distance, 3),
        })
    return hits


if __name__ == "__main__":
    import sys

    from dotenv import load_dotenv

    load_dotenv(".env")
    question = sys.argv[1] if len(sys.argv) > 1 else "Ormanda yangın görürsem ne yapmalıyım?"
    category = sys.argv[2] if len(sys.argv) > 2 else None

    print(f"Soru: {question} | kategori: {category or 'hepsi'}")
    for hit in search_documents(question, category=category):
        print(f"\n[{hit['source']} s.{hit['page']} | {hit['category']}] uzaklık={hit['distance']}")
        print(hit["text"][:300])
