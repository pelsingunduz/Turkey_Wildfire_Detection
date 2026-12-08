"""Kaynak doğrulama (guardrail) testleri -- ağ ve LLM yok."""
import json

from src.agent.citations import closest_source, fix_citations, retrieved_sources


def _search(*sources):
    hits = [{"source": s, "page": 1, "text": "metin"} for s in sources]
    return {"tool": "search_guidance", "arguments": "{}", "result": json.dumps(hits)}


def test_misspelled_source_is_fixed():
    """Eval'de gerçekten görülen hata: csgb -> csgt."""
    answer, fixes = fix_citations("Yerde yuvarlanın (csgt_rehber.pdf, s.6).", [_search("csgb_rehber.pdf")])
    assert answer == "Yerde yuvarlanın (csgb_rehber.pdf, s.6)."
    assert fixes == [{"from": "csgt_rehber.pdf", "to": "csgb_rehber.pdf"}]


def test_correct_source_is_untouched():
    text = "112'yi arayın (wwf_yangin_aninda.pdf, s.1)."
    assert fix_citations(text, [_search("wwf_yangin_aninda.pdf")]) == (text, [])


def test_unrelated_made_up_name_is_left_alone():
    """Benzeri olmayan uydurma adı başka bir tahmine çevirmiyoruz."""
    text = "Bilgi (rapor_2025.pdf, s.3)."
    assert fix_citations(text, [_search("csgb_rehber.pdf")]) == (text, [])


def test_several_names_and_repeats_in_one_answer():
    text = "A (csgt_rehber.pdf, s.5). B (csgt_rehber.pdf, s.6). C (orman_kanunux.pdf, s.36)."
    answer, fixes = fix_citations(text, [_search("csgb_rehber.pdf")])
    assert answer == "A (csgb_rehber.pdf, s.5). B (csgb_rehber.pdf, s.6). C (orman_kanunu.pdf, s.36)."
    assert len(fixes) == 2  # aynı düzeltme bir kez sayılır


def test_retrieved_sources_are_preferred_and_errors_ignored():
    trace = [
        _search("csgb_rehber.pdf", "ogm_sondurme.pdf"),
        {"tool": "search_guidance", "arguments": "{}", "result": '{"error": "Geçersiz kategori"}'},
        {"tool": "get_top_risk_regions", "arguments": "{}", "result": "[]"},
    ]
    assert retrieved_sources(trace) == ["csgb_rehber.pdf", "ogm_sondurme.pdf"]
    assert closest_source("csgt_rehber.pdf", retrieved_sources(trace)) == "csgb_rehber.pdf"


def test_empty_answer():
    assert fix_citations(None) == (None, [])
