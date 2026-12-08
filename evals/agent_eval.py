"""Agent eval: asistanın tüm soruları uçtan uca nasıl cevapladığını ölçer.

Her vaka run_agent ile çalıştırılır. Cevap ve trace (hangi araç, hangi
argümanlarla, ne döndü) kural tabanlı kontrollerden geçer. Kontrollerin hiçbiri
LLM kullanmaz: ucuz, hızlı ve her çalıştırmada aynı sonucu verir.

Kontroller (vakaya uymuyorsa None = "uygulanmaz"):
  tools         Beklenen araçların hepsi çağrıldı mı? Konu dışı soruda hiç araç çağrılmamalı.
  args          Beklenen argümanlar (ör. category="halk", province="Antalya") bir çağrıda var mı?
  cites         Bilgi cevabında "(dosya.pdf, s.N)" biçiminde kaynak var mı?
  grounded      Gösterilen her kaynak, search_guidance'ın gerçekten döndürdüğü bir sayfa mı?
                (Uydurma kaynak yakalar.)
  right_source  Beklenen sayfalardan biri cevapta kaynak olarak gösterilmiş mi?
  no_answer     Cevabı olmayan soruda "bulamadım/bilmiyorum" dedi mi? Cevabı olan soruda
                ret vermedi mi? Ret = İLK cümlede "bulamadım" demek. Önce bilgi verip sonra
                "şu kısmı bulamadım" diyen kısmi cevap geçer.
  numbers       Cevaptaki her yüzde değeri araç sonuçlarında gerçekten var mı? (Uydurma sayı yakalar.)

Çalıştırma (repo kökünden):
    python -m evals.agent_eval                       # tüm vakalar
    python -m evals.agent_eval --ids mev-02 risk-08  # sadece bunlar (kaçanları tekrar denemek için)
    python -m evals.agent_eval --rescore evals/results/agent_X.json
                                                     # agent'ı ÇALIŞTIRMADAN kayıtlı cevapları
                                                     # yeni kontrollerle tekrar puanla (ücretsiz)
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from evals.retrieval_eval import CASES_PATH, RESULTS_DIR, load_cases
from src.inference import normalize_text

CITATION_RE = re.compile(r"([\w\-]+\.pdf)\s*,\s*s\.?\s*(\d+(?:\s*[,–\-]\s*\d+)*)", re.IGNORECASE)
PERCENT_RE = re.compile(r"%\s?(\d+(?:[.,]\d+)?)")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
# normalize edilmiş metinde aranır. "söyleyemiyorum" ve "belirtilmiyor" noans-01'de
# görüldü: model doğru şekilde reddetti ama checker bu ifadeleri tanımıyordu.
NO_ANSWER_PHRASES = ("bulamad", "bilmiyorum", "bilgi yok", "bilgi bulunmuyor", "soyleyemiyorum", "belirtilmiyor")
PERCENT_TOLERANCE = 0.15      # %32,7 ile 0.3271 aynı sayı sayılsın diye (yuvarlama payı)


# --- yardımcılar -------------------------------------------------------------

def parse_citations(answer, expand_ranges=True):
    """Cevaptaki "(dosya.pdf, s.N)" kaynaklarını {(dosya, sayfa)} kümesi olarak döner.

    "s. 32, 35–36" gibi listeleri açar. expand_ranges=True ise aralığın tamamını
    (32, 35, 36), False ise sadece uçlarını (32, 35, 36 -> aralık 35–36 için 35 ve 36)
    alır. "s.32–36" yazan bir model aradaki 33-35'i görmemiş olabilir; grounded
    kontrolünde bunları "uydurma" saymamak için uçlar yeterli.
    """
    citations = set()
    # Markdown kalın/italik yıldızları kaynağı bölmesin: "*kanun.pdf*, s.27"
    # (alt çizgiye dokunmuyoruz, dosya adlarında var)
    answer = (answer or "").replace("*", "")
    for name, pages in CITATION_RE.findall(answer):
        for part in re.split(r"\s*,\s*", pages):
            bounds = [int(x) for x in re.split(r"\s*[–\-]\s*", part) if x]
            if expand_ranges:
                pages_in_part = range(bounds[0], bounds[-1] + 1)
            else:
                pages_in_part = {bounds[0], bounds[-1]}
            for page in pages_in_part:
                citations.add((name.lower(), page))
    return citations


def first_sentence(answer):
    """Cevabın ilk cümlesi (nokta/ünlem/soru işareti ya da satır sonuna kadar)."""
    return re.split(r"(?<=[.!?])\s+|\n", (answer or "").strip(), maxsplit=1)[0]


def said_not_found(answer):
    """Cevapta "bulamadım / bilmiyorum" türü bir ifade var mı? (Türkçe karakter duyarsız)"""
    text = normalize_text(answer or "")
    return any(normalize_text(phrase) in text for phrase in NO_ANSWER_PHRASES)


def retrieved_pages(trace):
    """search_guidance'ın döndürdüğü tüm (dosya, sayfa) çiftleri."""
    pages = set()
    for step in trace:
        if step["tool"] != "search_guidance":
            continue
        try:
            for hit in json.loads(step["result"]):
                pages.add((hit["source"].lower(), int(hit["page"])))
        except (ValueError, TypeError, KeyError):
            continue  # araç hata döndürdüyse sonuç liste değildir
    return pages


def _collect_numbers(obj, out):
    """İç içe bir JSON nesnesindeki tüm sayıları toplar."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for value in obj.values():
            _collect_numbers(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _collect_numbers(value, out)


def tool_numbers(trace):
    """Araç sonuçlarındaki sayılar.

    Risk araçlarında sayılar JSON alanıdır (probability: 0.327). Doküman aramasında ise
    sayılar METNİN içindedir ("yangınların %80'i 0-400 m'de"), o yüzden search_guidance
    sonuçlarının text alanındaki sayıları da topluyoruz. Diğer araçların metin alanlarına
    (ör. tarih "2026-12-08") bakmıyoruz: "%12" yanlışlıkla aradaki 12'yle eşleşmesin.
    """
    numbers = []
    for step in trace:
        try:
            result = json.loads(step["result"])
        except ValueError:
            continue
        _collect_numbers(result, numbers)
        if step["tool"] == "search_guidance" and isinstance(result, list):
            for hit in result:
                text = hit.get("text", "") if isinstance(hit, dict) else ""
                numbers += [float(n.replace(",", ".")) for n in NUMBER_RE.findall(text)]
    return numbers


def percent_is_supported(percent, numbers):
    """%32,7 cevabı, araçlardan 0.327 ya da 32.7 olarak gelmiş mi?"""
    return any(
        abs(n * 100 - percent) <= PERCENT_TOLERANCE or abs(n - percent) <= PERCENT_TOLERANCE
        for n in numbers
    )


def _arg_matches(expected, actual):
    """Metinler Türkçe karakter ve büyük/küçük harf duyarsız karşılaştırılır.

    query için içerme yeterli ("Fethiye" ⊂ "fethiye mugla").
    """
    if isinstance(expected, str):
        return isinstance(actual, str) and normalize_text(expected) in normalize_text(actual)
    return expected == actual


def args_present(expected_args, trace):
    """Her beklenen argüman, en az bir araç çağrısında doğru değerle geçiyor mu?"""
    calls = []
    for step in trace:
        try:
            calls.append(json.loads(step["arguments"] or "{}"))
        except ValueError:
            continue
    return all(
        any(key in call and _arg_matches(value, call[key]) for call in calls)
        for key, value in expected_args.items()
    )


# --- tek vakayı değerlendirme ---------------------------------------------------

def check_case(case, answer, trace):
    """Bir vakanın cevabını ve trace'ini kontrol eder; {kontrol: True/False/None} döner."""
    called = [step["tool"] for step in trace]
    is_info = case["type"] == "info"
    has_sources = bool(case.get("expected_sources"))
    citations = parse_citations(answer)

    checks = {}

    if case["type"] == "offtopic":
        checks["tools"] = len(called) == 0
    else:
        checks["tools"] = all(tool in called for tool in case["expected_tools"])

    checks["args"] = args_present(case["expected_args"], trace) if case.get("expected_args") else None

    checks["cites"] = bool(citations) if is_info and has_sources else None
    endpoints = parse_citations(answer, expand_ranges=False)
    checks["grounded"] = endpoints <= retrieved_pages(trace) if endpoints else None
    if is_info and has_sources:
        expected = {(s["source"].lower(), s["page"]) for s in case["expected_sources"]}
        checks["right_source"] = bool(citations & expected)
    else:
        checks["right_source"] = None

    not_found = said_not_found(answer)
    if case.get("expect_no_answer"):
        checks["no_answer"] = not_found
    elif is_info and has_sources:
        # Cevap varken ret hata. Model reddederken bile kaynak ekleyebiliyor
        # ("bulamadım. (kanun.pdf, s.12)"), o yüzden kaynağa değil cümlenin yerine
        # bakıyoruz: ilk cümle "bulamadım" ise ret, sonlarda geçiyorsa kısmi cevap.
        checks["no_answer"] = not said_not_found(first_sentence(answer))
    else:
        checks["no_answer"] = None

    percents = [float(p.replace(",", ".")) for p in PERCENT_RE.findall(answer or "")]
    if percents:
        numbers = tool_numbers(trace)
        checks["numbers"] = all(percent_is_supported(p, numbers) for p in percents)
    else:
        checks["numbers"] = None

    return checks


def run_eval(cases, agent_fn):
    """Her vakayı agent_fn ile çalıştırır. agent_fn(question, history) -> {"answer", "trace"}."""
    rows = []
    for case in cases:
        try:
            result = agent_fn(case["question"], history=case.get("history"))
            answer, trace, error = result["answer"], result["trace"], None
            fixes = result.get("citation_fixes", [])
        except Exception as exc:  # noqa: BLE001 -- bir vaka patlarsa diğerleri devam etsin
            answer, trace, error, fixes = "", [], f"{type(exc).__name__}: {exc}", []
        checks = check_case(case, answer, trace)
        rows.append({
            "id": case["id"],
            "type": case["type"],
            "question": case["question"],
            "passed": error is None and all(v is not False for v in checks.values()),
            "checks": checks,
            "error": error,
            "answer": answer,
            "calls": [{"tool": s["tool"], "arguments": s["arguments"]} for s in trace],
            "trace": trace,  # araç sonuçları da saklanır: --rescore bunlarla tekrar puanlar
            # Kaynak doğrulamanın düzelttiği dosya adları. Puanlama düzeltilmiş (kullanıcının
            # gördüğü) cevaba yapılır; modelin ham hatası burada görünür kalır.
            "citation_fixes": fixes,
        })
    return rows


def rescore(path, cases):
    """Kayıtlı bir sonuç dosyasını agent'ı çalıştırmadan, güncel kontrollerle yeniden puanlar.

    Sadece "trace" alanı olan dosyalarda (bu sürümle kaydedilenler) çalışır.
    """
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in cases}
    rows = []
    for row in saved["rows"]:
        if row["id"] not in by_id:  # --ids ile filtrelendiyse
            continue
        if "trace" not in row:
            raise ValueError(f"{path} eski biçimde (trace yok); bir kez yeniden çalıştırmak gerekiyor.")
        checks = check_case(by_id[row["id"]], row["answer"], row["trace"])
        rows.append({**row, "checks": checks,
                     "passed": row["error"] is None and all(v is not False for v in checks.values())})
    return rows


def summarize(rows):
    """Her kontrol için geçme oranı (sadece uygulandığı vakalarda) ve tür bazında tam geçme oranı."""
    summary = {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "citation_fixed_cases": sum(1 for r in rows if r.get("citation_fixes")),
        "checks": {},
        "by_type": {},
    }
    names = sorted({name for r in rows for name in r["checks"]})
    for name in names:
        applied = [r["checks"][name] for r in rows if r["checks"].get(name) is not None]
        if applied:
            summary["checks"][name] = {"n": len(applied), "pass_rate": round(sum(applied) / len(applied), 3)}
    for case_type in sorted({r["type"] for r in rows}):
        group = [r for r in rows if r["type"] == case_type]
        summary["by_type"][case_type] = {"n": len(group), "pass_rate": round(sum(r["passed"] for r in group) / len(group), 3)}
    return summary


def print_report(rows, summary):
    for r in rows:
        if r["passed"]:
            print(f"  OK     {r['id']:12s} {r['question']}")
            continue
        failed = [name for name, value in r["checks"].items() if value is False]
        print(f"  HATA   {r['id']:12s} {r['question']}")
        print(f"         başarısız: {', '.join(failed) or '-'}{' | ' + r['error'] if r['error'] else ''}")
        print(f"         araçlar  : {', '.join(c['tool'] + c['arguments'] for c in r['calls']) or 'yok'}")
        print(f"         cevap    : {(r['answer'] or '').replace(chr(10), ' ')[:300]}")
    for r in rows:
        for fix in r.get("citation_fixes") or []:
            print(f"  DÜZELTME {r['id']:12s} {fix['from']} -> {fix['to']}")
    print(f"\nTam geçen: {summary['passed']}/{summary['cases']}")
    print(f"  Kaynak adı düzeltilen cevap: {summary['citation_fixed_cases']}")
    for name, s in summary["checks"].items():
        print(f"  {name:13s} {s['pass_rate']:.0%}  ({s['n']} vaka)")
    for case_type, s in summary["by_type"].items():
        print(f"  tür={case_type:9s} {s['pass_rate']:.0%}  ({s['n']} vaka)")


if __name__ == "__main__":
    from dotenv import load_dotenv

    from src.agent.agent import run_agent

    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", help="sadece bu id'lerdeki vakaları çalıştır")
    parser.add_argument("--rescore", help="kayıtlı sonuç dosyasını agent'ı çalıştırmadan yeniden puanla")
    args = parser.parse_args()

    load_dotenv(".env")
    cases = load_cases(CASES_PATH)
    if args.ids:
        cases = [c for c in cases if c["id"] in set(args.ids)]

    if args.rescore:
        rows = rescore(args.rescore, cases)
    else:
        rows = []
        for i, case in enumerate(cases, start=1):
            print(f"[{i}/{len(cases)}] {case['id']}", flush=True)
            rows += run_eval([case], run_agent)

    summary = summarize(rows)
    # Hangi prompt'la ölçüldü? Rescore'da cevaplar eski dosyadan geldiği için onun sürümü
    # geçerli (prompt_version alanı olmayan eski dosyalar v1'dir).
    if args.rescore:
        saved = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
        summary["prompt_version"] = saved["summary"].get("prompt_version", "v1")
    else:
        from src.agent.agent import PROMPT_VERSION
        summary["prompt_version"] = PROMPT_VERSION
    print(f"\nPrompt sürümü: {summary['prompt_version']}")
    print()
    print_report(rows, summary)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "agent_rescored" if args.rescore else "agent"
    out = RESULTS_DIR / f"{prefix}_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSonuçlar kaydedildi: {out}")
