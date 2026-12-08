"""Streamlit Cloud uygulamasını uyumaktan korur.

Streamlit Community Cloud, bir süre ziyaretçi gelmeyen uygulamaları uyutur.
Bu script gerçek bir tarayıcıyla (headless Chromium) siteyi açar:
  - Uygulama ayaktaysa: ziyaret trafik sayılır, uyku sayacı sıfırlanır.
  - Uygulama uyumuşsa: "Yes, get this app back up!" butonuna basıp uyandırır.

Neden curl değil de tarayıcı? Streamlit sayfası JavaScript ve websocket ile
yüklenir; düz bir HTTP isteği uygulamayı "ziyaret edilmiş" saydırmayabilir.

Çalıştırma:  python scripts/keep_awake.py [URL]
GitHub Actions'ta .github/workflows/keep_awake.yml ile düzenli çalışır.
"""
import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

APP_URL = "https://turkiyeormanyanginitespiti.streamlit.app/"
WAKE_BUTTON_TEXT = "get this app back up"  # uyku ekranındaki butonun metni (bir kısmı)
PAGE_TIMEOUT_MS = 60_000                   # sayfanın açılması için en fazla 60 sn
WAKE_WAIT_MS = 120_000                     # uyandırılan uygulamanın kalkması için en fazla 2 dk


def keep_awake(url=APP_URL):
    """Siteyi açar, uyuyorsa uyandırır. Dönüş: "awake" ya da "woken"."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, timeout=PAGE_TIMEOUT_MS, wait_until="domcontentloaded")

        button = page.get_by_role("button", name=WAKE_BUTTON_TEXT)
        try:
            button.wait_for(timeout=15_000)  # uyku ekranı varsa birkaç saniyede görünür
        except PlaywrightTimeout:
            # Buton yok: uygulama zaten ayakta. Biraz bekleyip websocket'in
            # bağlanmasına izin veriyoruz ki ziyaret gerçekten sayılsın.
            page.wait_for_timeout(20_000)
            browser.close()
            return "awake"

        button.click()
        # Uyanma birkaç dakika sürebilir; buton kaybolana kadar bekliyoruz.
        button.wait_for(state="detached", timeout=WAKE_WAIT_MS)
        page.wait_for_timeout(20_000)
        browser.close()
        return "woken"


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else APP_URL
    status = keep_awake(target)
    print(f"{target}: {'zaten ayaktaydı' if status == 'awake' else 'uyandırıldı'}")
