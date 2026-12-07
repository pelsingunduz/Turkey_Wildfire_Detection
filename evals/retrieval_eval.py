"""Retrieval eval: RAG aramasını LLM olmadan ölçer.

Her bilgi sorusu için search_documents doğrudan çağrılır ve beklenen
sayfalardan biri ilk k sonuç içinde mi diye bakılır.

Metrikler:
  hit@k : beklenen sayfa ilk k sonuçta olan soruların oranı
  MRR   : 1 / (ilk doğru sonucun sırası) ortalaması. İlk sırada gelirse 1,
          ikinci sırada 0.5, hiç gelmezse 0. Sadece "buldu mu" değil
          "ne kadar üstte buldu" sorusunu da cevaplar.

Çalıştırma (repo kökünden):
    python -m evals.retrieval_eval
    python -m evals.retrieval_eval --k 6
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

CASES_PATH = Path("evals/cases.jsonl")
RESULTS_DIR = Path("evals/results")


def load_cases(path=CASES_PATH):
    """JSONL dosyasını okur: her satır bir vaka."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_hit_rank(hits, expected_sources):
    """Beklenen (dosya, sayfa) çiftlerinden birinin kaçıncı sırada geldiğini döner (1'den başlar).

    Hiç gelmediyse None.
    """
    expected = {(s["source"], s["page"]) for s in expected_sources}
    for rank, hit in enumerate(hits, start=1):
        if (hit["source"], hit["page"]) in expected:
            return rank
    return None


def evaluate_retrieval(cases, search_fn, k=4, use_category=True):
    """Her bilgi sorusu için aramayı çalıştırır, vaka bazında sonuç listesi döner.

    search_fn: search_documents ya da testlerde sahtesi.
    use_category: True ise vakadaki beklenen kategoriyle filtreler (agent'ın
    doğru kategoriyi seçtiği varsayımı), False ise tüm dokümanlarda arar.
    """
    rows = []
    for case in cases:
        if case["type"] != "info" or not case.get("expected_sources"):
            continue  # cevabı olmayan sorular ve risk soruları burada ölçülmez
        category = case.get("expected_args", {}).get("category") if use_category else None
        hits = search_fn(case["question"], category=category, k=k)
        rank = first_hit_rank(hits, case["expected_sources"])
        rows.append({
            "id": case["id"],
            "question": case["question"],
            "category": category,
            "rank": rank,
            "returned": [f"{h['source']}:s{h['page']}" for h in hits],
        })
    return rows


def summarize(rows):
    """Vaka sonuçlarından hit oranı ve MRR hesaplar."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "hit_rate": 0.0, "mrr": 0.0}
    hits = sum(1 for r in rows if r["rank"] is not None)
    mrr = sum(1 / r["rank"] for r in rows if r["rank"] is not None) / n
    return {"n": n, "hit_rate": round(hits / n, 3), "mrr": round(mrr, 3)}


def print_report(rows, summary, title):
    print(f"\n=== {title} ===")
    for r in rows:
        mark = f"#{r['rank']}" if r["rank"] else "KAÇTI"
        print(f"  {mark:6s} {r['id']:12s} {r['question']}")
        if r["rank"] is None:
            print(f"         gelenler: {', '.join(r['returned'])}")
    print(f"  -> hit@k = {summary['hit_rate']:.0%} ({summary['n']} soru), MRR = {summary['mrr']:.2f}")


if __name__ == "__main__":
    from dotenv import load_dotenv

    from src.rag.retriever import search_documents

    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    load_dotenv(".env")
    cases = load_cases()

    report = {"k": args.k, "created": datetime.now().isoformat(timespec="seconds")}
    for use_category, title in [(True, "Kategori filtresiyle"), (False, "Filtresiz")]:
        rows = evaluate_retrieval(cases, search_documents, k=args.k, use_category=use_category)
        summary = summarize(rows)
        print_report(rows, summary, f"{title}, k={args.k}")
        report["with_category" if use_category else "no_category"] = {"summary": summary, "rows": rows}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"retrieval_k{args.k}_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSonuçlar kaydedildi: {out}")
