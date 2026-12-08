"""src/agent testleri.

Gerçek OpenAI'ye istek ATILMAZ: LLM'in yerine, önceden yazılmış cevapları
sırayla döndüren sahte bir istemci (FakeClient) kullanıyoruz. Böylece agent
DÖNGÜSÜNÜN doğru çalıştığını (araçları çağırıyor mu, sonuçları geri veriyor
mu, sınırda duruyor mu) ücretsiz, hızlı ve her seferinde aynı sonuçla test
edebiliyoruz. LLM'in CEVAP KALİTESİNİ ölçmek ayrı bir iş (eval, Adım 5).
"""

import json
from types import SimpleNamespace

import pytest

from src import features, inference
from src.agent.agent import run_agent
from src.agent.tools import MAX_TOP_N, run_tool


@pytest.fixture(autouse=True)
def no_weather_network(monkeypatch):
    """Testler hava durumu API'sine çıkmasın."""
    monkeypatch.setattr(features, "fetch_forecast_weather", lambda *args, **kwargs: None)
    monkeypatch.setattr(inference, "fetch_forecast_weather_batch", lambda coords, target_date: [None] * len(coords))


# --- Sahte LLM yardımcıları -------------------------------------------------

def tool_call(call_id, name, arguments):
    """LLM'in "şu aracı çağır" isteğinin sahte hali."""
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def llm_reply(content=None, tool_calls=None):
    """client.chat.completions.create'in döndürdüğü nesnenin sahte hali."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    """Her create() çağrısında senaryodaki bir sonraki cevabı döndürür ve
    LLM'e gönderilen mesajları kaydeder (sonra kontrol edebilmek için)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent_messages = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sent_messages.append(list(kwargs["messages"]))
        return self.replies.pop(0)


# --- Agent döngüsü ----------------------------------------------------------

def test_agent_chains_tools_and_returns_final_answer():
    client = FakeClient([
        llm_reply(tool_calls=[tool_call("c1", "find_regions", {"query": "fethiye"})]),
        llm_reply(tool_calls=[tool_call("c2", "get_region_report", {"grid_id": "36.5_29.0"})]),
        llm_reply(content="Fethiye'de yarın risk düşük."),
    ])

    result = run_agent("Fethiye'de yarın risk ne?", client=client)

    assert result["answer"] == "Fethiye'de yarın risk düşük."
    assert [step["tool"] for step in result["trace"]] == ["find_regions", "get_region_report"]
    # Son istekte LLM, her araç isteğini ve hemen ardından sonucunu görmeli
    roles = [m["role"] for m in client.sent_messages[-1]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]


def test_tool_error_is_sent_back_to_llm():
    """Yanlış grid_id'de agent çökmemeli; hata LLM'e iletilmeli ki düzeltebilsin."""
    client = FakeClient([
        llm_reply(tool_calls=[tool_call("c1", "get_region_report", {"grid_id": "uydurma"})]),
        llm_reply(content="Bu bölgeyi bulamadım."),
    ])

    run_agent("Uydurma'da risk ne?", client=client)

    tool_message = client.sent_messages[-1][-1]
    assert tool_message["role"] == "tool"
    assert "find_regions" in json.loads(tool_message["content"])["error"]


def test_agent_stops_after_max_steps():
    """LLM durmadan araç isterse döngü sınırda durmalı (sonsuz döngü = sonsuz fatura)."""
    endless = [llm_reply(tool_calls=[tool_call(f"c{i}", "find_regions", {"query": "muğla"})]) for i in range(10)]
    client = FakeClient(endless)

    result = run_agent("?", client=client, max_steps=3)

    assert len(result["trace"]) == 3
    assert "cevaplayamadım" in result["answer"]


# --- Araçlar ----------------------------------------------------------------

def test_unknown_tool_is_rejected():
    assert "Bilinmeyen araç" in json.loads(run_tool("sil_her_seyi", "{}"))["error"]


def test_top_risk_n_is_clamped():
    result = json.loads(run_tool("get_top_risk_regions", json.dumps({"n": 1000})))
    assert len(result) == MAX_TOP_N


def test_agent_fixes_misspelled_source_in_final_answer(monkeypatch):
    """Kaynak doğrulama run_agent'ın son cevabına uygulanır ve düzeltme raporlanır."""
    from src.agent import tools

    hits = [{"source": "csgb_rehber.pdf", "page": 6, "category": "profesyonel", "article": "", "text": "yuvarlan"}]
    monkeypatch.setattr(tools, "search_documents", lambda query, category=None: hits)
    client = FakeClient([
        llm_reply(tool_calls=[tool_call("c1", "search_guidance", {"query": "üstü yanan kişi"})]),
        llm_reply(content="Yerde yuvarlanın (csgt_rehber.pdf, s.6)."),
    ])

    result = run_agent("Birinin üstü yanarsa ne yapmalı?", client=client)

    assert result["answer"] == "Yerde yuvarlanın (csgb_rehber.pdf, s.6)."
    assert result["citation_fixes"] == [{"from": "csgt_rehber.pdf", "to": "csgb_rehber.pdf"}]
