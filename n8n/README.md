# n8n: Günlük Yangın Riski Özeti (Telegram)

Her sabah 08:00'de (İstanbul saati) Türkiye'de ertesi gün yangın olasılığı en
yüksek 10 bölgeyi Telegram'a gönderen n8n workflow'u. Tamamen ücretsiz: n8n
self-hosted (Docker), Telegram botu ücretsiz, LLM yok.

## Nasıl çalışıyor?

```
GitHub Actions (4 saatte bir)
  python -m src.daily_summary  ─►  outputs/daily_summary.json  (repoya commit)

n8n (Mac'te Docker)
  Schedule Trigger 08:00
    → HTTP Request  (raw.githubusercontent.com/.../outputs/daily_summary.json, Response Format: JSON)
    → Code (JS)     Türkçe mesaj; weather_used=false ise not ekler
    → Telegram      Send Message, Text = {{ $json.text }}
```

n8n modeli çalıştırmıyor; sadece hazır JSON'u okuyup biçimlendiriyor. ML
kodu Python'da kalıyor, n8n tarafında model, venv ya da API key gerekmiyor.

Öğrenilen n8n kavramları: **trigger** (akışı ne başlatır), **node** (her
adım), **item** (node'lar arası taşınan `[{ json: {...} }]` nesneleri),
**expression** (`{{ $json.text }}` ile önceki node'un verisine erişim),
**credential** (token'ın workflow'dan ayrı, şifreli saklanması),
**publish/active** (zamanlayıcının devreye girmesi).

## Kurulum

### 1. n8n'i Docker ile başlat

```bash
docker volume create n8n_data
docker run -d --restart unless-stopped --name n8n -p 5678:5678 \
  -e GENERIC_TIMEZONE="Europe/Istanbul" -e TZ="Europe/Istanbul" \
  -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

- `-v n8n_data:...`: workflow ve credential'lar volume'de kalır, container silinse de kaybolmaz.
- `TZ`: Schedule Trigger'ın 08:00'i İstanbul saatine göre olsun diye (yoksa UTC).
- `-d --restart unless-stopped`: arka planda çalışır, Docker Desktop açılınca kendiliğinden başlar.

http://localhost:5678 adresini açıp yerel bir owner hesabı oluşturun.
Faydalı komutlar: `docker logs -f n8n`, `docker stop n8n`, `docker start n8n`.

### 2. Telegram botu

1. Telegram'da **@BotFather** → `/newbot` → isim ve `_bot` ile biten kullanıcı adı. Verilen token'ı kimseyle paylaşmayın.
2. Yeni botunuzu açıp **Start**'a basın (bot, ona önce siz yazmadan mesaj atamaz; yoksa "chat not found").
3. Chat id'nizi **@userinfobot**'tan ya da `https://api.telegram.org/bot<TOKEN>/getUpdates` çıktısındaki `"chat":{"id":...}` alanından alın.

### 3. Workflow'u içe aktar

1. n8n'de **Create workflow** → sol üstteki **⋯** → **Import JSON** → `n8n/daily_risk_summary.json`.
2. Telegram node'unu açın:
   - **Credential**: yeni bir **Telegram API** credential'ı oluşturup token'ı girin.
   - **Chat ID**: `YOUR_CHAT_ID` yerine kendi chat id'nizi yazın.
3. Alttaki **Execute workflow** ile test edin, sonra **Save** ve **Publish**.

## Sınırlamalar

- n8n Mac'te çalıştığı için Mac 08:00'de kapalı ya da uykudaysa o günün mesajı gelmez (kaçırılan çalıştırma telafi edilmez).
- Türkiye geneli 1282 hücre için hava durumu Open-Meteo'nun ücretsiz limitine takılabiliyor; o zaman tahmin hava durumu olmadan yapılır ve mesajda belirtilir.
- `raw.githubusercontent.com` birkaç dakikalık önbellek tutar; pipeline'dan hemen sonra eski JSON gelebilir.
