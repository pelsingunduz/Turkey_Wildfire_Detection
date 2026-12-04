"""
Yangın risk agent'ı -- framework kullanmadan, düz OpenAI tool calling.

Döngü:
  1. Mesajları (sistem talimatı + geçmiş + soru) ve araç listesini LLM'e gönder.
  2. LLM araç çağırmak isterse: her çağrıyı run_tool ile çalıştır, sonucu
     "tool" mesajı olarak geçmişe ekle, 1. adıma dön.
  3. LLM araç çağırmadan metin döndürürse: bu son cevaptır, döngüden çık.

Terminalden denemek için (repo kök dizininde):
    python -m src.agent.agent "Fethiye'de yarın yangın riski ne?"
"""

import os

from openai import OpenAI

from src.agent.tools import TOOLS, run_tool
from src.inference import today_in_turkey

DEFAULT_MODEL = "gpt-6-luna"
MAX_STEPS = 6  # sonsuz döngüye karşı: en fazla kaç kez LLM'e gidilir

SYSTEM_PROMPT = """Sen Türkiye için bir orman yangını risk asistanısın. Bugünün tarihi: {today}.

Kurallar:
- Sayısal bilgileri SADECE araçlardan al, asla tahmin uydurma. Araç sonucu yoksa "bilmiyorum" de.
- Kullanıcı sadece bir İL adı söylerse (ör. "Muğla", ilçe belirtmeden), get_top_risk_regions'ı
  province ile çağırıp o ilin en riskli 3-5 bölgesini göster.
- Kullanıcı bir İLÇE adı söylerse önce find_regions ile grid_id bul. Birden fazla hücre çıkarsa
  ilkini kullan ve bölgenin birden fazla hücreye bölündüğünü belirt.
- Yangın olasılığını yüzde olarak ve hangi gün (target_date) için olduğunu söyleyerek ver.
- Şiddet, sıcak nokta tahmini ve anomali SON TESPİT GÜNÜNE aittir; tarihini mutlaka belirt,
  bunları yarına aitmiş gibi anlatma.
- weather_used false ise olasılığın hava durumu olmadan hesaplandığını söyle.
- Kısa ve sade Türkçe yaz. Bunlar model tahminidir; kesinlik iddia etme.
- "Ne yapmalıyım", tahliye, korunma, yasak, ceza, söndürme gibi BİLGİ sorularında search_guidance
  çağır. Vatandaş sorularında category="halk", yasak/ceza/izin sorularında category="mevzuat" kullan.
- search_guidance sonuçlarını kullanırken SADECE dönen metinlere dayan, kendi bilgini ekleme.
  Her bilginin sonunda kaynağını parantez içinde ver, ör. (wwf_yangin_aninda.pdf, s.1).
- Dönen metinler soruyu cevaplamıyorsa "Dokümanlarımda bu konuda bilgi bulamadım." de.
- Orman yangınıyla ilgisiz sorularda bu konuda yardımcı olabileceğini kibarca söyle."""


def run_agent(question, history=None, client=None, model=None, max_steps=MAX_STEPS):
    """Bir soruyu agent döngüsüyle cevaplar.

    history: önceki sohbet, [{"role": "user"|"assistant", "content": ...}, ...]
    client:  OpenAI istemcisi; testlerde sahte bir istemci verilir.
    Dönüş:   {"answer": str, "trace": [her araç çağrısı: tool, arguments, result]}
             trace, agent'ın NE yaptığını görmek (ve dashboard'da göstermek) için.
    """
    client = client or OpenAI()
    model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)

    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(today=today_in_turkey().date())}]
    messages += history or []
    messages.append({"role": "user", "content": question})
    trace = []

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            # gpt-6-luna, chat.completions üzerinde araçlarla birlikte yalnızca "none" kabul ediyor.
            # Düşünerek araç kullanımı için Responses API (/v1/responses) gerekir.
            reasoning_effort="none",
        )
        message = response.choices[0].message

        # Araç çağrısı yoksa LLM son cevabını yazmış demektir.
        if not message.tool_calls:
            return {"answer": message.content, "trace": trace}

        # LLM'in araç isteğini geçmişe ekliyoruz -- API, her "tool" sonucundan önce
        # onu isteyen assistant mesajını görmek ister (tool_call_id ile eşleştirir).
        messages.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in message.tool_calls
            ],
        })

        for call in message.tool_calls:
            result = run_tool(call.function.name, call.function.arguments)
            trace.append({"tool": call.function.name, "arguments": call.function.arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return {
        "answer": "Üzgünüm, bu soruyu izin verilen adım sayısı içinde cevaplayamadım. "
                  "Soruyu daha basit sormayı dener misin?",
        "trace": trace,
    }


if __name__ == "__main__":
    import sys

    from dotenv import load_dotenv

    load_dotenv()
    question = " ".join(sys.argv[1:]) or "Yarın Türkiye'de en riskli 5 bölge hangisi?"
    result = run_agent(question)
    for step in result["trace"]:
        print(f"🔧 {step['tool']}({step['arguments']})")
    print()
    print(result["answer"])
