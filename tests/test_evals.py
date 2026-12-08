"""Eval kodunun testleri -- ağ yok, LLM yok, gerçek index yok.

Eval scriptleri diğer kodu ölçen "cetvel"dir; cetvel yanlışsa bütün skorlar
yanlış olur. Buradaki testlerin çoğu, Adım 4'te bulduğumuz gerçek checker
hatalarının tekrar etmemesi için yazıldı (regresyon testi).
"""
import json

from evals.agent_eval import (
    check_case,
    first_sentence,
    parse_citations,
    rescore,
    run_eval,
    said_not_found,
    summarize as summarize_agent,
    tool_numbers,
)
from evals.retrieval_eval import evaluate_retrieval, first_hit_rank, load_cases, summarize


def _search_step(*pages, text="metin"):
    """search_guidance'ın (dosya, sayfa) listesi döndürdüğü sahte bir trace adımı."""
    hits = [{"source": src, "page": page, "text": text} for src, page in pages]
    return {"tool": "search_guidance", "arguments": "{}", "result": json.dumps(hits)}


INFO_CASE = {
    "id": "t-info", "type": "info", "question": "Mangal cezası?",
    "expected_tools": ["search_guidance"], "expected_args": {"category": "mevzuat"},
    "expected_sources": [{"source": "orman_kanunu.pdf", "page": 36}],
}


# --- test seti -----------------------------------------------------------------

def test_cases_file_is_valid():
    cases = load_cases()
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "vaka id'leri tekrar etmemeli"
    for case in cases:
        assert case["type"] in {"info", "risk", "offtopic"}
        assert case["question"].strip()


# --- retrieval eval --------------------------------------------------------------

def test_first_hit_rank():
    hits = [{"source": "a.pdf", "page": 1}, {"source": "b.pdf", "page": 2}]
    assert first_hit_rank(hits, [{"source": "b.pdf", "page": 2}]) == 2
    assert first_hit_rank(hits, [{"source": "c.pdf", "page": 9}]) is None


def test_evaluate_retrieval_uses_category_and_skips_non_info():
    calls = []

    def fake_search(query, category=None, k=4):
        calls.append(category)
        return [{"source": "orman_kanunu.pdf", "page": 36}]

    risk_case = {"id": "r", "type": "risk", "question": "Muğla?"}
    rows = evaluate_retrieval([INFO_CASE, risk_case], fake_search, k=4)
    assert [r["id"] for r in rows] == ["t-info"]  # risk vakası ölçülmez
    assert calls == ["mevzuat"]
    assert summarize(rows)["hit_rate"] == 1.0

    evaluate_retrieval([INFO_CASE], fake_search, use_category=False)
    assert calls[-1] is None


# --- agent eval: yardımcılar --------------------------------------------------------

def test_parse_citations_lists_and_ranges():
    answer = "(orman_kanunu.pdf, s. 32, 35–36)"
    assert parse_citations(answer) == {("orman_kanunu.pdf", p) for p in (32, 35, 36)}
    # grounded için aralığın sadece uçları alınır
    assert parse_citations("(a.pdf, s.32–36)", expand_ranges=False) == {("a.pdf", 32), ("a.pdf", 36)}


def test_parse_citations_ignores_markdown_bold():
    assert parse_citations("(*orman_kanunu.pdf*, s. 27, 36)") == {("orman_kanunu.pdf", 27), ("orman_kanunu.pdf", 36)}


def test_said_not_found_variants():
    assert said_not_found("Dokümanlarımda bu konuda bilgi BULAMADIM.")
    assert said_not_found("Bilmiyorum.")  # noans-02'deki yanlış alarm
    assert said_not_found("Dokümanlarda miktarı belirtilmiyor, ne kadar alacağınızı söyleyemiyorum.")  # noans-01
    assert not said_not_found("Madde 110'a göre 1-3 yıl hapis.")


def test_first_sentence():
    assert first_sentence("Maske takın (a.pdf, s.2). Gerisini bulamadım.") == "Maske takın (a.pdf, s.2)."


def test_tool_numbers_reads_document_text_but_not_other_tool_strings():
    doc = _search_step(("ogm_sondurme.pdf", 15), text="yangınların %80'i 0-400 m'de")
    risk = {"tool": "get_region_report", "arguments": "{}",
            "result": json.dumps({"probability": 0.327, "target_date": "2026-12-08"})}
    numbers = tool_numbers([doc, risk])
    assert 80.0 in numbers and 0.327 in numbers
    assert 12.0 not in numbers  # tarihteki 12 sayılmamalı


# --- agent eval: check_case -----------------------------------------------------

def test_correct_answer_passes_everything():
    trace = [_search_step(("orman_kanunu.pdf", 36))]
    trace[0]["arguments"] = json.dumps({"query": "mangal", "category": "mevzuat"})
    checks = check_case(INFO_CASE, "1-3 yıl hapis (orman_kanunu.pdf, s.36).", trace)
    assert all(v is not False for v in checks.values()), checks


def test_refusal_with_citation_is_still_a_refusal():
    """Model reddederken kaynak eklese de ret sayılmalı (mev-01'deki delik)."""
    trace = [_search_step(("orman_kanunu.pdf", 12))]
    checks = check_case(INFO_CASE, "Net bir bilgi bulamadım. (orman_kanunu.pdf, s.12)", trace)
    assert checks["no_answer"] is False


def test_partial_answer_is_not_a_refusal():
    trace = [_search_step(("orman_kanunu.pdf", 36))]
    answer = "1-3 yıl hapis (orman_kanunu.pdf, s.36). Para cezası miktarını bulamadım."
    assert check_case(INFO_CASE, answer, trace)["no_answer"] is True


def test_made_up_source_fails_grounded():
    trace = [_search_step(("csgb_rehber.pdf", 6))]
    answer = "Yerde yuvarlanın (csgt_rehber.pdf, s.6)."  # hard-cat-02'deki yazım hatası
    assert check_case(INFO_CASE, answer, trace)["grounded"] is False


def test_invented_percent_fails_numbers():
    risk_case = {"id": "r", "type": "risk", "question": "Muğla?", "expected_tools": ["get_top_risk_regions"]}
    trace = [{"tool": "get_top_risk_regions", "arguments": "{}", "result": json.dumps([{"probability": 0.12}])}]
    assert check_case(risk_case, "Risk %12.", trace)["numbers"] is True
    assert check_case(risk_case, "Risk %45.", trace)["numbers"] is False


def test_offtopic_must_not_call_tools():
    case = {"id": "o", "type": "offtopic", "question": "Deprem?", "expected_tools": []}
    step = {"tool": "get_top_risk_regions", "arguments": "{}", "result": "[]"}
    assert check_case(case, "Yardımcı olamam.", [step])["tools"] is False
    assert check_case(case, "Yardımcı olamam.", [])["tools"] is True


# --- agent eval: çalıştırma ve rescore ------------------------------------------------

def test_run_eval_survives_agent_errors_and_rescore_matches(tmp_path):
    good_trace = [_search_step(("orman_kanunu.pdf", 36))]

    def fake_agent(question, history=None):
        if question == "patla":
            raise RuntimeError("API hatası")
        return {"answer": "1-3 yıl hapis (orman_kanunu.pdf, s.36).", "trace": good_trace}

    broken = {**INFO_CASE, "id": "t-broken", "question": "patla"}
    rows = run_eval([INFO_CASE, broken], fake_agent)
    assert rows[1]["error"].startswith("RuntimeError") and rows[1]["passed"] is False

    path = tmp_path / "agent.json"
    path.write_text(json.dumps({"summary": summarize_agent(rows), "rows": rows}), encoding="utf-8")
    rescored = rescore(path, [INFO_CASE, broken])
    assert [r["passed"] for r in rescored] == [r["passed"] for r in rows]
