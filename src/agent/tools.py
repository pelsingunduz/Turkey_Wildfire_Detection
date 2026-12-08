"""
Agent'ın çağırabileceği araçlar (tools).

LLM kod çalıştıramaz; sadece "şu aracı şu argümanlarla çağır" diye bir istek
üretebilir. Bu dosya iki şey tanımlar:
  1. TOOLS: LLM'e gösterilen araç listesi (isim + açıklama + JSON Schema).
     LLM hangi aracı ne zaman çağıracağına SADECE bu açıklamalara bakarak
     karar verir -- bu yüzden açıklamalar bir tür prompt'tur.
  2. run_tool(): LLM'in isteğini gerçek Python fonksiyonuna çeviren köprü.
     Sonucu (ya da hatayı) JSON metni olarak döndürür; bu metin LLM'e geri
     verilir.
"""

import json

from src.inference import find_regions, get_region_report, get_top_risk_regions
from src.rag.ingest import CATEGORIES
from src.rag.retriever import search_documents

MAX_TOP_N = 20  # LLM'in bir seferde isteyebileceği en fazla bölge sayısı

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "find_regions",
            "description": (
                "Türkiye'de il veya ilçe adına göre grid hücrelerini (yaklaşık 27x21 km'lik "
                "bölgeler) arar. Kullanıcı bir yer adı söylediğinde, get_region_report için "
                "gereken grid_id'yi bulmak üzere ÖNCE bunu çağır. Bir ilçe birden fazla "
                "hücreye düşebilir; her sonuçta grid_id, il, ilçe ve koordinat vardır. "
                "Türkçe karakter ve büyük/küçük harf duyarsızdır."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "İl veya ilçe adı, ör. 'Muğla', 'Fethiye', 'marmaris'.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_region_report",
            "description": (
                "Bir grid hücresi için dört modelin sonucunu döndürür: yarın (target_date) "
                "yangın olasılığı (0-1), hava durumu tahmini, ve bölgedeki SON TESPİT GÜNÜNE "
                "ait şiddet sınıfı, sıcak nokta tahmini ve anomali durumu. Son üçü yarın "
                "için değil, last_detection.date günü içindir; bunu cevapta belirt. "
                "grid_id'yi bilmiyorsan önce find_regions çağır."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "grid_id": {
                        "type": "string",
                        "description": "find_regions'ın döndürdüğü grid_id, ör. '36.5_29.0'.",
                    },
                },
                "required": ["grid_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_risk_regions",
            "description": (
                "Yarın için yangın olasılığı en yüksek bölgeleri büyükten küçüğe sıralar. "
                "'En riskli yerler neresi?' gibi sorular için kullan. İsteğe bağlı olarak "
                "tek bir ille sınırlandırılabilir. Sadece olasılık döner; bir bölgenin "
                "ayrıntısı için get_region_report kullan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {
                        "type": "integer",
                        "description": f"Kaç bölge döneceği (1-{MAX_TOP_N}, varsayılan 10).",
                    },
                    "province": {
                        "type": "string",
                        "description": "Sadece bu ildeki bölgeler, ör. 'Antalya'. Tüm Türkiye için boş bırak.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_guidance",
            "description": (
                "Orman yangınlarıyla ilgili resmi dokümanlarda (OGM, ÇSGB, MGM, WWF, Hacettepe, "
                "Orman Kanunu, yangın yönetmeliği) anlamca arama yapar ve en ilgili metin "
                "parçalarını kaynak dosya ve sayfa numarasıyla döndürür. 'Yangın görürsem ne "
                "yapmalıyım?', 'tahliye nasıl olur?', 'ormanda ateş yakmanın cezası ne?' gibi "
                "BİLGİ sorularında kullan. Risk, olasılık ve tahmin soruları için KULLANMA, "
                "onlar için diğer araçlar var."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Aranacak soru, kullanıcının sorusunun kendisi ya da sade hali.",
                    },
                    "category": {
                        "type": "string",
                        "enum": list(CATEGORIES),
                        "description": (
                            "Aramayı daraltmak için doküman kitlesi: 'halk' = vatandaşa yönelik "
                            "ne yapmalı rehberleri, 'mevzuat' = yasaklar, cezalar, izinler, "
                            "'profesyonel' = söndürme ekipleri için müdahale ve iş güvenliği, "
                            "'bilimsel' = hava durumu ve yangın ilişkisi. Emin değilsen boş bırak."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def _top_risk(n=10, province=None):
    """LLM çok büyük ya da geçersiz bir n isterse 1..MAX_TOP_N aralığına çekeriz."""
    n = max(1, min(int(n), MAX_TOP_N))
    return get_top_risk_regions(n=n, province=province)


def _search_guidance(query, category=None):
    """Doküman araması. LLM'e mesafeyi değil, sadece kaynak, sayfa, (varsa) madde ve metni veriyoruz."""
    hits = search_documents(query, category=category)
    results = []
    for h in hits:
        item = {"source": h["source"], "page": h["page"]}
        if h.get("article"):
            item["article"] = h["article"]
        item["text"] = h["text"]
        results.append(item)
    return results


# Araç adı -> gerçek Python fonksiyonu. LLM'in uydurduğu bir isim burada yoksa
# hiçbir kod çalışmaz; bu, LLM'in neyi çağırabileceğini sınırlayan "beyaz liste".
_FUNCTIONS = {
    "find_regions": find_regions,
    "get_region_report": get_region_report,
    "get_top_risk_regions": _top_risk,
    "search_guidance": _search_guidance,
}


def run_tool(name, arguments_json):
    """LLM'in araç çağrısını çalıştırır ve sonucu JSON metni olarak döndürür.

    Hata olursa programı çökertmek yerine hatayı da JSON olarak döndürürüz:
    LLM hata mesajını okuyup kendini düzeltebilir (ör. yanlış grid_id yerine
    önce find_regions çağırmak).
    """
    if name not in _FUNCTIONS:
        return json.dumps({"error": f"Bilinmeyen araç: {name}"}, ensure_ascii=False)
    try:
        args = json.loads(arguments_json or "{}")
        result = _FUNCTIONS[name](**args)
    except Exception as exc:  # noqa: BLE001 -- her hata LLM'e geri bildirilmeli
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False)
