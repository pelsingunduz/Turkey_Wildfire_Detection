"""Kaynak doğrulama (guardrail): LLM'in cevabındaki dosya adlarını kodla denetler.

Model bazen kaynak adını yanlış yazıyor (ör. "csgb_rehber.pdf" yerine
"csgt_rehber.pdf"). İçerik doğru olsa da kullanıcı o adla bir dosya bulamaz.
Bunu prompt'la "dikkatli yaz" diyerek çözmek güvenilir değil; cevabı kullanıcıya
göstermeden önce deterministik bir kontrolden geçiriyoruz:

  - Bilinen bir dosya adıysa dokunma.
  - Değilse en yakın bilinen adı bul (difflib). O turda gerçekten aranan
    dosyalara öncelik ver. Benzerlik yeterince yüksekse düzelt.
  - Yakın bir ad yoksa DEĞİŞTİRME: uydurma bir adı başka bir tahmine çevirmek
    istemiyoruz; bunu eval'deki grounded kontrolü yakalamaya devam eder.
"""
import difflib
import json
import re

from src.rag.ingest import DOC_CATEGORIES

KNOWN_SOURCES = tuple(DOC_CATEGORIES)  # data/docs içindeki 7 PDF'in adı
PDF_NAME_RE = re.compile(r"[\w\-]+\.pdf", re.IGNORECASE)
MIN_SIMILARITY = 0.8  # "csgt_rehber.pdf" ile "csgb_rehber.pdf" ≈ 0.93


def retrieved_sources(trace):
    """search_guidance'ın bu turda döndürdüğü dosya adları (sırayla, tekrarsız)."""
    sources = []
    for step in trace:
        if step["tool"] != "search_guidance":
            continue
        try:
            hits = json.loads(step["result"])
        except ValueError:
            continue
        if isinstance(hits, list):
            for hit in hits:
                if isinstance(hit, dict) and hit.get("source") and hit["source"] not in sources:
                    sources.append(hit["source"])
    return sources


def closest_source(name, retrieved=()):
    """Bilinmeyen bir dosya adına en yakın bilinen adı döner; yeterince yakın yoksa None.

    Önce o turda dönen dosyalar arasında, bulamazsa tüm bilinen dosyalarda arar.
    """
    for candidates in (list(retrieved), list(KNOWN_SOURCES)):
        match = difflib.get_close_matches(name.lower(), candidates, n=1, cutoff=MIN_SIMILARITY)
        if match:
            return match[0]
    return None


def fix_citations(answer, trace=()):
    """Cevaptaki yanlış yazılmış dosya adlarını düzeltir.

    Dönüş: (düzeltilmiş cevap, [{"from": yanlış, "to": doğru}, ...])
    """
    if not answer:
        return answer, []
    retrieved = retrieved_sources(trace)
    fixes = []

    def replace(match):
        name = match.group(0)
        if name.lower() in KNOWN_SOURCES:
            return name
        better = closest_source(name, retrieved)
        if better is None:
            return name
        if {"from": name, "to": better} not in fixes:
            fixes.append({"from": name, "to": better})
        return better

    return PDF_NAME_RE.sub(replace, answer), fixes
