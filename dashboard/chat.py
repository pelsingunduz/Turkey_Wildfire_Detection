"""
Dashboard'un "Asistan" sekmesi: yangın risk agent'ı ile sohbet.

app.py bu dosyadaki render_chat() fonksiyonunu ikinci sekmenin içinde çağırır.
Sohbet kodunu ayrı bir dosyada tutmak, 300 satırlık app.py'yi büyütmemek için.
"""

import os
import sys

import streamlit as st

# src.agent'ı bulabilmek için repo kökünü import yoluna ekle (app.py'deki
# sys.path.append(os.path.abspath('src')) ile aynı mantık: repo kökünden çalıştırılıyor).
sys.path.append(os.path.abspath('.'))
from src.agent.agent import run_agent  # noqa: E402

MAX_HISTORY = 10  # LLM'e gönderilen en fazla önceki mesaj (token = maliyet)


def render_chat():
    st.caption(
        "Örnek sorular: \"Fethiye'de yarın risk ne?\", \"Antalya'da en riskli 3 yer neresi?\", "
        "\"Ormanda yangın görürsem ne yapmalıyım?\" "
        "Cevaplar model tahminidir, resmî bir uyarı değildir."
    )


    # st.session_state, sayfa her yeniden çalıştığında (her tıklamada)
    # kaybolmayan bir sözlük. Sohbet geçmişini burada tutuyoruz.
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Mesajlar bu kutunun içinde, yazma alanı onun altında dursun diye.
    history_box = st.container()
    question = st.chat_input("Yangın riski ya da yangında ne yapmalı hakkında sor...")
   
   
    with history_box:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if question:
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Modeller çalıştırılıyor..."):
                    try:
                        result = run_agent(question, history=st.session_state.messages[-MAX_HISTORY:])
                        answer = result["answer"]
                    except Exception as exc:  # noqa: BLE001 -- kullanıcıya çökme değil, mesaj göster
                        result = {"trace": []}
                        answer = f"Şu an cevap veremiyorum ({type(exc).__name__}). Lütfen biraz sonra tekrar dene."
                st.markdown(answer)

            

            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
