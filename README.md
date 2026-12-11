# 🔥 Türkiye Orman Yangını Erken Tespit Sistemi

🔗 **Canlı demo:** [turkiyeormanyanginitespiti.streamlit.app](https://turkiyeormanyanginitespiti.streamlit.app/)
📍 **Yol haritası:** [Turkey Wildfire Detection Roadmap](https://github.com/users/pelsingunduz/projects/2/views/1)

NASA FIRMS uydu verisi ve Open-Meteo hava durumuyla beslenen, Türkiye
genelinde orman yangını riskini **dört makine öğrenmesi modeliyle** analiz
eden uçtan uca bir sistem. Sonuçlar bir harita dashboard'unda gösteriliyor
ve **tool calling kullanan bir LLM asistanına** Türkçe soru sorularak da
sorgulanabiliyor. Asistan, resmi dokümanlar (Orman Kanunu, OGM, ÇSGB, MGM,
WWF...) üzerinde **RAG** ile "ne yapmalıyım?" sorularına **kaynak göstererek**
cevap veriyor ve doğruluğu **47 vakalık bir eval setiyle** ölçülüyor.

> "Antalya'da yarın yangın riski en yüksek yerler neresi?"
> "Ormanda mangal yakmanın cezası ne?"

Asistan bu sorulara cevabı uydurmuyor: risk sorularında modelleri çalıştıran
fonksiyonları çağırıp sadece onların döndürdüğü sayılarla, bilgi sorularında
ise dokümanlardan bulduğu metinlerle ve `(orman_kanunu.pdf, s.36)` gibi
kaynaklarla cevap veriyor.

## Neler Yapıyor?

| Bileşen | Soru | Model |
|---|---|---|
| Yangın olasılığı | Bu bölgede yarın yangın olur mu? | XGBoost (hava durumu dahil) |
| Risk sınıflandırma | Tespit edilen yangının şiddeti düşük/orta/yüksek mi? | XGBoost |
| Zaman serisi | Bir sonraki gün kaç sıcak nokta beklenir? | Random Forest Regressor |
| Anomali tespiti | Bu bölge kendi geçmişine göre sıra dışı mı? | z-score (std tabanlı) |
| Asistan (agent) | Doğal dildeki soruyu doğru araçlarla cevaplamak | OpenAI tool calling |
| Doküman arama (RAG) | Yangında ne yapmalı, ceza ne, yasak mı? | OpenAI embedding + Chroma |
| Günlük bildirim | Yarın en riskli 10 bölge hangisi? (her sabah Telegram'a) | n8n (self-hosted) |

Veri her 4 saatte bir otomatik çekiliyor, modeller otomatik yeniden
eğitiliyor ve dashboard her zaman en güncel modelle çalışıyor.

## Mimari

```
NASA FIRMS API (VIIRS_NOAA20_NRT canlı + VIIRS_SNPP_SP geçmiş)
Open-Meteo API (sıcaklık, yağış, rüzgar: archive + forecast)
        │
        ▼
INGESTION ── GitHub Actions, her 4 saatte bir + 3 yıllık backfill
        │
        ▼
FEATURE ENGINEERING (src/features.py)
  temizlik · Türkiye sınır filtresi · UTC→TR saati · 0.25° grid
  günlük özet · tam panel (grid × gün) · il bazlı hava durumu füzyonu
        │
        ▼
4 MODEL (src/models/) ── otomatik yeniden eğitim, outputs/models/*.joblib
  olasılık · sınıflandırma · zaman serisi · anomali
        │
        ▼
TAHMİN KATMANI (src/inference.py) ── Streamlit'ten bağımsız, test edilebilir
  find_regions · get_region_report · get_top_risk_regions
        │
        │                     7 resmi PDF (data/docs/)
        │                              │
        │                              ▼
        │                     RAG (src/rag/) ── sayfa / madde bazlı chunk
        │                       text-embedding-3-small · Chroma (data/vectorstore)
        │                              │
        ├──────────────────────────────┤
        ▼                              ▼
AGENT (src/agent/)              DASHBOARD (Streamlit)
  OpenAI tool calling             🗺️ Harita: bölge seç, 4 panel + LLM özeti
  4 araç, en fazla 6 adım         💬 Asistan: sohbet arayüzü (agent'ı çağırır)
  kaynak doğrulama guardrail'i
        │
        ▼
EVAL (evals/) ── 47 vaka · retrieval (hit@k, MRR) · 7 kural tabanlı agent kontrolü

GÜNLÜK BİLDİRİM
  get_top_risk_regions ─► outputs/daily_summary.json (her 4 saatte, Actions)
        ─► n8n (Mac'te Docker, her sabah 08:00) ─► Telegram botu
```

## 💬 Asistan (AI Agent)

Asistan, bir framework (LangChain vb.) kullanmadan, OpenAI'ın
`chat.completions` API'si üzerinde **elle yazılmış bir tool-calling
döngüsü**. Amaç, agent'ın içinde ne olduğunu satır satır görebilmek.

**Araçlar** (`src/agent/tools.py`), tahmin katmanındaki fonksiyonların
birebir karşılığı:

| Araç | Ne yapar |
|---|---|
| `find_regions(query)` | "Fethiye", "mugla" gibi bir ismi grid hücrelerine çevirir |
| `get_region_report(grid_id)` | Bir hücre için 4 modelin çıktısı + hava durumu |
| `get_top_risk_regions(n, province)` | Türkiye'de ya da bir ilde en riskli n bölge |
| `search_guidance(query, category)` | Resmi dokümanlarda anlamsal arama; metni kaynak dosya, sayfa ve (mevzuatta) madde ile döner |

**Döngü** (`src/agent/agent.py`):

1. Kullanıcının sorusu, sistem prompt'u ve sohbet geçmişiyle LLM'e gider.
2. LLM bir araç çağırmak isterse araç çalıştırılır, sonucu JSON olarak LLM'e geri verilir.
3. LLM cevabı yazana kadar bu tekrar eder, en fazla `MAX_STEPS = 6` kez.

**Güvenlik ve doğruluk kuralları:**

- **Sayılar sadece araçlardan gelir.** Sistem prompt'u, LLM'in kendi
  bildiği ya da tahmin ettiği bir sayıyı yazmasını yasaklıyor.
- **Araç whitelist'i:** LLM sadece tanımlı dört fonksiyonu çağırabiliyor
  (`_FUNCTIONS` sözlüğü); bilinmeyen bir isim ya da bozuk argüman hata
  fırlatmıyor, `{"error": ...}` olarak LLM'e geri dönüyor ve LLM düzeltebiliyor.
- **Girdi sınırı:** `n` her zaman 1-20 aralığına çekiliyor (`MAX_TOP_N`),
  LLM "1000 bölge göster" dese bile.
- **İl sorusu ≠ ilk hücre:** "Muğla'da risk ne?" gibi sadece il adı geçen
  sorularda tek bir hücre yerine `get_top_risk_regions(province=...)`
  kullanılıyor. (İlk versiyon ilin ilk hücresini seçiyordu, o hücrenin son
  tespiti de 2023'tendi.)
- **Dürüst uyarılar:** Hava durumu alınamadıysa ya da bölgenin son tespiti
  eskiyse, asistan bunu cevabında belirtiyor.
- **Bilgi soruları sadece dokümanlardan:** `search_guidance` sonuçlarına
  dayanmayan bilgi yazılmıyor, her bilgi `(dosya.pdf, s.N)` ile kaynaklanıyor.
  Kısmi cevap serbest (bulduğunu verip eksik kısmı söylüyor); hiçbir şey
  bulamazsa "Dokümanlarımda bu konuda bilgi bulamadım" diyor ve kaynak
  göstermiyor.
- **Kaynak doğrulama guardrail'i** (`src/agent/citations.py`): Model ÇSGB
  rehberini sistematik olarak `csgt_rehber.pdf` diye yazıyordu. Cevap
  kullanıcıya gitmeden önce dosya adları bilinen 7 dosyayla karşılaştırılıyor,
  yanlış yazılan ad `difflib` ile en yakın bilinen ada düzeltiliyor
  (benzerlik eşiği 0.8). Benzeri olmayan bir ad değiştirilmiyor; düzeltmeler
  `citation_fixes` alanında raporlanıyor, yani modelin hatası gizlenmiyor.
- **Konu dışı sorular** kibarca ve hiçbir araç çağrılmadan reddediliyor.

**Prompt sürümleri:** `PROMPT_VERSION` (şu an `v3`) her eval sonucuna
kaydediliyor; hangi skorun hangi prompt'la alındığı karışmıyor.

**Testler** (`tests/test_agent.py`): Gerçek API yerine sahte bir
`FakeClient` enjekte ediliyor, böylece döngünün araç çağırma, hata yönetimi
ve adım sınırı davranışı internetsiz ve ücretsiz test ediliyor.

Komut satırından da kullanılabiliyor:

```bash
python -m src.agent.agent "Antalya'da yarın en riskli yerler neresi?"
```

## 📚 RAG: Resmi Dokümanlardan Kaynaklı Cevap

Asistan, "yangın görürsem ne yapmalıyım?", "ormanda mangal yakmanın cezası
ne?" gibi bilgi sorularını 7 resmi dokümana dayanarak cevaplıyor. Dosyalar,
kurumları ve indirme bağlantıları [`data/docs/KAYNAKLAR.md`](data/docs/KAYNAKLAR.md)'de.

| Kategori | Dokümanlar | Ne için |
|---|---|---|
| `halk` | WWF Türkiye, Hacettepe Halk Sağlığı | Yangın anında ne yapmalı, tahliye, dumandan korunma |
| `profesyonel` | OGM söndürme rehberi, ÇSGB iş güvenliği rehberi | Söndürme, ekipman, ilk yardım, zehirlenme |
| `mevzuat` | 6831 sayılı Orman Kanunu, Orman Yangınları Yönetmeliği | Yasaklar, cezalar, ihbar, gönüllülük |
| `bilimsel` | MGM orman yangını ve meteoroloji makalesi | Hava durumu, istatistikler, erken uyarı |

**İndeksleme** (`src/rag/ingest.py`, `python -m src.rag.ingest`):

1. PDF'ler `pypdf` ile sayfa sayfa okunuyor ve temizleniyor (satır sonunda
   bölünen kelimeler birleştiriliyor).
2. **Chunking:**
   - Halk, profesyonel ve bilimsel dokümanlar sayfa içinde 800 karakterlik,
     100 karakter örtüşen parçalara bölünüyor; bir parça hiçbir zaman iki
     sayfaya taşmıyor, böylece her parçanın tek bir sayfa numarası var.
   - **Mevzuat madde madde bölünüyor.** Sayfa bazlı bölmede Orman Kanunu
     Madde 110'un (cezalar) başı bir önceki maddeyle aynı parçaya düşüyordu
     ve "ceza" sorularında hiç bulunamıyordu. Artık `Madde N` başlıklarından
     kesiliyor, 800 karakterden uzun maddeler ayrıca bölünüyor ve her parça
     başladığı sayfayı alıyor.
   - **Contextual chunk header:** Mevzuat parçalarının embedding'i
     "Orman Kanunu (6831), Madde 110" başlığıyla birlikte hesaplanıyor ama
     başlık saklanan metne eklenmiyor. İlk denemede başlık metne eklenmişti
     ve model kaynağı dosya adı yerine bu başlıkla yazmaya başlamıştı; eval
     bunu yakaladı.
3. Parçalar OpenAI `text-embedding-3-small` ile vektöre çevriliyor (100'lük
   gruplar) ve Chroma'ya kosinüs benzerliğiyle yazılıyor. Her parçanın
   metadata'sı: `source`, `page`, `category`, `article`.
4. İndeks (`data/vectorstore/`, ~580 parça) repoya commit'leniyor; Streamlit
   Cloud aynı indeksi kullanıyor, sunucuda embedding hesaplanmıyor.

**Arama** (`src/rag/retriever.py`): `search_documents(query, category, k=4)`.
Kategori filtresi Chroma'nın `where` koşuluyla uygulanıyor. Neden var:
"yangın görürsem ne yapmalıyım?" sorusunda filtresiz arama itfaiyeci
talimatlarını getiriyordu, vatandaş rehberi ancak 6. sırada çıkıyordu.
Filtre retrieval isabetini %80'den %87'ye çıkardı (aşağıda).

## 📏 Değerlendirme (Eval)

LLM'li bir sistemi "birkaç soru sordum, iyi görünüyor" diye değil, sabit bir
test setiyle ölçmek için `evals/` klasörü kuruldu. Bütün iyileştirmeler bu
ölçümle yönlendirildi.

**Test seti** (`evals/cases.jsonl`, 47 vaka): 33 bilgi sorusu (halk,
mevzuat, profesyonel, bilimsel; kategori tuzakları; cevabı dokümanlarda
olmayan 3 soru; bir takip sorusu), 10 risk sorusu (yazım hatalı "fetiye de
risk var mı" dahil) ve 4 konu dışı soru. Her bilgi vakasında beklenen kaynak
sayfa düzeyinde yazılı.

**1. Retrieval eval** (`python -m evals.retrieval_eval`): LLM yok, sadece
arama. Beklenen sayfa ilk k sonuçta mı (hit@k), kaçıncı sırada (MRR)?

| k=4 | hit@4 | MRR |
|---|---|---|
| Kategori filtresi yok | %80 | 0.65 |
| Kategori filtresiyle | %87 | 0.71 |

Mangal cezası sayfasının 2. sırada geldiği görüldü; yani "bulamadım"
cevabının sebebi arama değil, LLM'di. Bu ayrım bir sonraki adımı belirledi.

**2. Agent eval** (`python -m evals.agent_eval`): Her soru gerçek agent'tan
geçiyor; cevap ve araç izi (trace) 7 kural tabanlı kontrolden geçiyor.
LLM-as-judge kullanılmıyor: kontroller ucuz, hızlı ve her seferinde aynı.

| Kontrol | Ne yakalar |
|---|---|
| `tools` | Doğru araç çağrıldı mı? Konu dışı soruda hiç araç çağrılmamalı |
| `args` | Doğru kategori / il seçildi mi? |
| `cites` | Bilgi cevabında kaynak var mı? |
| `grounded` | Gösterilen her kaynak gerçekten aramadan dönmüş mü? (uydurma kaynak) |
| `right_source` | Beklenen sayfalardan biri gösterilmiş mi? |
| `no_answer` | Cevap varken reddetmiyor, cevap yokken uydurmuyor mu? |
| `numbers` | Cevaptaki her yüzde araç sonuçlarında var mı? (uydurma sayı) |

**İlerleme:**

| Adım | Tam geçen | Bilgi soruları | right_source | Ne değişti |
|---|---|---|---|---|
| Baseline (prompt v1) | 31/47 | %55 | %57 | — |
| Prompt v2 | 43/47 | %88 | %87 | Kategori kişiye göre değil konuya göre; kısmi cevap serbest; kanun maddeleri arası atıf (76 → 110) |
| Madde bazlı chunking + prompt v3 | 45/47 | %94 | %93 | Madde 110 artık bulunuyor; kaynak her zaman dosya adıyla |
| + Kaynak doğrulama guardrail'i | 44/47 | %91 | %90 | 2 yanlış dosya adı düzeltildi, grounded %100 |

Risk soruları ve uydurma sayı kontrolü (`numbers`) her adımda %100 kaldı.
Son satırdaki 1 vakalık düşüş guardrail'den değil, koşudan koşuya LLM
değişkenliğinden geliyor (aşağıda).

**Öğrendiklerim:**

- **En büyük sorun uydurma değil, aşırı retti.** "Sadece dönen metinlere
  dayan" kuralı modeli o kadar ürkek yapmıştı ki doğru sayfa önündeyken bile
  "bulamadım" diyordu. Prompt v2 bunu %64'ten %100'e taşıdı.
- **Cetvel de yanılabilir.** Checker'da üç hata bulundu ("Bilmiyorum"u ret
  saymamak, reddederken kaynak ekleyen cevabı kısmi cevap sanmak, doküman
  metnindeki sayıları görmemek). Her biri `tests/test_evals.py`'de bir
  regresyon testi oldu.
- **`--rescore`:** Sonuç dosyaları araç çıktılarını da sakladığı için checker
  değişince agent yeniden çalıştırılmadan, ücretsiz ve gürültüsüz yeniden
  puanlanabiliyor. Böylece checker düzeltmesinin etkisi prompt
  değişikliğinin etkisiyle karışmıyor.
- **Test setini düzeltmek de iz bırakmalı.** İki vakada model, etiketlenmemiş
  ama doğru bir kaynak buldu (ihbar yükümlülüğü için Kanun Madde 68). Bu
  sayfalar beklenen kaynaklara eklendi ve nedeni vakanın `notes` alanına
  yazıldı.
- **LLM koşudan koşuya değişiyor.** Aynı kod ve aynı prompt'la skor ±2 vaka
  oynayabiliyor; tek koşuya dayanan küçük farklar anlamlı değil.

```bash
python -m evals.retrieval_eval            # LLM'siz, ~1 dk
python -m evals.agent_eval                # 47 vaka, gerçek API çağrıları
python -m evals.agent_eval --ids mev-02   # sadece seçili vakalar
python -m evals.agent_eval --rescore evals/results/agent_X.json   # yeniden puanla
```

Sonuçlar `evals/results/` altına prompt sürümüyle birlikte JSON olarak
kaydediliyor.

## Tahmin Katmanı (`src/inference.py`)

Dört modelin tahmin üretme mantığı dashboard'dan ayrılarak tek bir modüle
taşındı. Aynı fonksiyonları dashboard, agent ve ileride bir API ya da
zamanlanmış uyarı aynı şekilde kullanıyor. Modeller ve veri `lru_cache`
ile bir kez yükleniyor.

```python
from src.inference import find_regions, get_region_report, get_top_risk_regions

find_regions("mugla")                          # Türkçe karakter ve büyük/küçük harf duyarsız arama
get_region_report("38.5_26.75")                # bir hücre için 4 modelin çıktısı (JSON'a çevrilebilir)
get_top_risk_regions(n=10, province="Antalya") # bir ildeki en riskli 10 bölge
```

- **"Yarın" gerçekten yarın:** Tarih, verinin son günü değil
  `today_in_turkey()` (Europe/Istanbul) üzerinden hesaplanıyor.
- **Toplu hesaplama:** `get_top_risk_regions`, tüm hücrelerin
  feature'larını vektörel hesaplıyor; testler bunun tek hücreli
  fonksiyonla aynı sonucu verdiğini doğruluyor.
- **İl filtresi hava durumundan önce:** İl verildiğinde sadece o ilin
  hücreleri için hava durumu çekiliyor (Antalya için ~1300 yerine ~30
  konum). Bu, Open-Meteo'nun ücretsiz kotasına takılmayı önledi ve sonucu
  ciddi şekilde değiştirdi:

  | Antalya, en riskli bölge | Olasılık |
  |---|---|
  | Önce (hava durumu kotaya takılıp atlanıyordu): Elmalı | %0.71 |
  | Sonra (hava durumu ile): Aksu | %26.5 |
  | | Serik %24.1 · Manavgat %18.2 |

## Otomasyon

`.github/workflows/data_pipeline.yml`, GitHub Actions üzerinde **her 4
saatte bir** çalışıyor, bilgisayar kapalıyken bile:

1. FIRMS API'den yeni veri çekilir.
2. Hava durumu artımlı güncellenir (sadece eksik günler).
3. Veri işlenir; günlük özet ve olasılık paneli güncellenir.
4. Dört model yeniden eğitilir.
5. Yarın için en riskli 10 bölge `outputs/daily_summary.json`'a yazılır
   (`python -m src.daily_summary`).
6. Veri, modeller ve özet repoya commit'lenir.

`.github/workflows/keep_awake.yml` ise **6 saatte bir** canlı uygulamayı
ziyaret ediyor. Streamlit Community Cloud'un ücretsiz katmanı trafiksiz kalan
uygulamaları uyutuyor. İlk denemede pipeline'ın sonuna basit bir `curl`
eklenmişti ama uygulama yine uyuyordu: Streamlit sayfası JavaScript ve
websocket ile yüklendiği için düz bir HTTP isteği ziyaret sayılmıyor.
`scripts/keep_awake.py` bu yüzden Playwright ile gerçek bir tarayıcı açıyor;
uygulama uyumuşsa "Yes, get this app back up!" butonuna basıp uyandırıyor.

### n8n ile günlük Telegram özeti

Her sabah 08:00'de en riskli 10 bölge Telegram'a geliyor. Akış
`n8n/daily_risk_summary.json` dosyasında, 4 node'dan oluşuyor:

```
Schedule Trigger (08:00, Europe/Istanbul)
  → HTTP Request   raw.githubusercontent.com/.../outputs/daily_summary.json
  → Code (JS)      Türkçe mesajı oluşturur, hava durumu yoksa not düşer
  → Telegram       BotFather ile açılmış bot, Send Message
```

Neden böyle bölündü: n8n modeli çalıştırmıyor, sadece "postacı". Tahmin
zaten GitHub Actions'ta hesaplanıyor; n8n tarafında Python, model ya da API
key gerekmiyor. n8n ücretsiz, self-hosted olarak Docker'da çalışıyor; kurulum
ve içe aktarma adımları [`n8n/README.md`](n8n/README.md) dosyasında.

API key'ler GitHub Secrets / Streamlit Secrets üzerinden geliyor, kodda
hiçbir yerde açık değil. Telegram bot token'ı sadece n8n'in şifreli
credential deposunda duruyor; dışa aktarılan workflow'da yok.

## Tasarım Kararları ve Gerekçeleri

### Veri

- **Tek sensör (VIIRS):** Çoklu sensör, duplicate tespitini zorlaştırırdı;
  VIIRS'in ~375m çözünürlüğü küçük yangınları da yakalıyor.
- **Canlı kaynak SNPP'den NOAA-20'ye geçirildi (Kasım 2026):** Suomi NPP'nin
  NRT akışı 2026-11-02'de kesildi; FIRMS API hata vermeden **boş** CSV
  döndürdü ve pipeline üç hafta boyunca fark edilmeden boş veri topladı.
  Canlı kaynak aynı VIIRS cihazını taşıyan `VIIRS_NOAA20_NRT`'ye çevrildi,
  boşluk NOAA-20 verisiyle dolduruldu. Geçişten önce iki uydu aynı dönemde
  karşılaştırıldı (Ekim 2026, 5 günlük pencereler):

  | 5 günlük pencere | SNPP | NOAA-20 |
  |---|---|---|
  | 2026-10-01 | 1512 | 1464 |
  | 2026-10-10 | 2511 | 2719 |
  | 2026-10-20 | 1918 | 1750 |
  | 2026-10-28 | 342 | 409 |

  Fark ±%15 içinde ve yönü tutarsız (sistematik kayma yok), bu yüzden
  modeller yeniden kalibrasyon gerektirmiyor. Aynı şeyin sessizce tekrar
  olmaması için `ingestion.py`, art arda 6 çalıştırma (~24 saat) boş
  dönerse GitHub Actions job'ını başarısız sayıyor.
- **3 yıllık backfill (SP + NRT hibrit):** Geçmiş için bilimsel kalitedeki
  `VIIRS_SNPP_SP` tercih edildi, henüz işlenmemiş son aylar için NRT'ye
  düşülüyor. Veri seti ~260 satırdan ~46.000 satıra (bölge × gün) çıktı.
- **0.25° grid:** 0.5° Akdeniz kıyısı gibi bölgesel farkları eritiyor, 0.1°
  ise çoğu hücreyi boş bırakıyor; 0.25° ilçe ölçeğine yakın bir denge.
- **Günlük özet:** Uydu geçişleri düzensiz olduğu için saatlik dilimler
  güvenilir değil.
- **Duplicate ingestion bilinçli:** FIRMS her çekimde son 24 saati
  döndürüyor; 4 saatlik çekim bir çalıştırma başarısız olsa bile veri
  kaybını önlüyor, `drop_duplicates()` pipeline'ın kalıcı parçası.
- **Ham ve işlenmiş veri ayrı:** `data/raw` asla değişmiyor,
  `data/processed` her an yeniden üretilebilir.
- **Yerel cron yerine GitHub Actions:** Laptop uyurken veri kaybolmasın diye.

### Modelleme

- **Kronolojik train/test split:** Rastgele split, modelin geleceği görerek
  eğitilmesine (data leakage) yol açardı.
- **Olasılık modelinde target leakage önleme:** `avg_brightness`, `avg_frp`
  gibi sadece yangın olduktan sonra ölçülebilen değerler feature değil.
  Sadece konum, takvim, geçmiş oranlar, komşu hücrelerin geçmişi ve hava
  durumu kullanılıyor.
- **Aşırı sınıf dengesizliği (~%3.3 yangın):** `class_weight='balanced'` ve
  `scale_pos_weight`; başarı ölçütü accuracy değil ROC-AUC ve yangın
  sınıfının precision/recall'u.
- **Risk etiketleri veriden türetildi:** `fire_count`'un %50/%80/%90
  yüzdelikleri düşük/orta/yüksek sınırlarını belirliyor.
- **Sınıflandırmada beş algoritma karşılaştırıldı** (RF, XGBoost, LR, SVM,
  KNN; ağaç dışı modellerde `StandardScaler`). Küçük veride LR öndeydi,
  backfill sonrası XGBoost'a geçildi.
- **Zaman serisi tahminleri 0'da kırpılıyor:** Negatif "sıcak nokta sayısı"
  anlamsız, `np.clip(tahmin, 0, None)`.
- **Anomali baseline'ı bugünü hariç tutuyor:** `shift(1)` ile bir anomali
  kendi ortalamasını yükseltip kendini normalleştiremiyor.
- **Anomalide standart sapma tabanı:** Geçmişi hep aynı olan bir hücrede
  std=0 oluyor ve z-score hesaplanamıyordu. Örneğin Fethiye'nin geçmişi
  1, 1, 1 iken 16 sıcak nokta görüldüğünde anomali işaretlenmiyordu. Artık
  std en az `MIN_BASELINE_STD = 1` alınıyor: Fethiye z=15 ile işaretleniyor,
  küçük dalgalanmalardan gelen gürültü azaldığı için toplam anomali sayısı
  1589'dan 1147'ye düştü.

### Servis katmanı ve LLM

- **Hava durumu, eğitimdekiyle aynı şekilde:** Eğitim verisi her ilin
  hücrelerinin ortalama merkezinden çekilen archive verisiyle üretildi;
  tahminde de aynı il merkezleri için forecast isteniyor ve her hücre kendi
  ilinin değerini alıyor (training/serving skew yok). İlk sürüm hücre başına
  soruyordu: Open-Meteo'nun ücretsiz katmanı her konumu ayrı çağrı saydığı
  için ~1290 hücre dakikalık limiti aşıyor ve Türkiye geneli sıralamada hava
  durumu hiç kullanılamıyordu. 81 il merkezi tek isteğe sığıyor.
- **Sabit ısı kaynakları sıralamadan çıkarılıyor:** FIRMS bacaları,
  rafineri alevlerini ve termik santralleri de "sıcak nokta" olarak görüyor.
  Ham veride "sabit kaynak" etiketi olmadığı için istatistikle ayrılıyor: tüm
  günlerin en az %30'unda **ve** ayların en az %90'ında tespit veren hücreler
  (22 hücre: Aliağa, İskenderun, Karabük, Soma, Kütahya, Dilovası...)
  `static_source=True` işaretleniyor ve "en riskli bölgeler" sıralamasına
  alınmıyor. Orman yangını mevsimsel ve aralıklı olduğu için bu iki koşulu
  birlikte sağlamıyor. Bölge raporunda hücre görünmeye devam ediyor.
- **Adalet kuralı:** Bir sıralamada hücrelerin sadece bir kısmı için hava
  durumu alınabildiyse, hiçbirinde kullanılmıyor. Aksi halde hava durumu
  olan hücreler olmayanlarla haksız şekilde karşılaştırılırdı.
- **Bayat veri uyarısı:** Son tespit 3 günden eskiyse dashboard "veri X
  gündür güncellenmedi" uyarısı gösteriyor; tahmin etiketleri "Son Tespitin
  Ertesi Günü" diyor, "yarın" demiyor.
- **Model adı ortam değişkeninde:** `gpt-4.1-nano` kullanımdan kaldırılıp
  404 vermeye başlayınca model adı koddan çıkarıldı: `OPENAI_MODEL`
  (varsayılan `gpt-6-luna`). Bu bir reasoning modeli; araçlarla birlikte
  `chat.completions` üzerinde sadece `reasoning_effort="none"` çalışıyor ve
  `temperature` desteklenmiyor.
- **LLM'e güvenli fallback:** API hatası, kota ya da bağlantı sorunu olursa
  dashboard elle yazılmış şablon özete düşüyor. Aynı bölge + aynı gün için
  sonuçlar cache'leniyor.
- **Büyük ara modeller commit'lenmiyor:** Sadece dashboard'un kullandığı
  resmi modeller repoda.

## Model Karşılaştırmaları

### Yangın Olasılığı: ~1.4M satır, kronolojik split

| Model | ROC-AUC | Precision (yangın) | Recall (yangın) | F1 (yangın) |
|---|---|---|---|---|
| **XGBoost** | **0.91** | 0.19 | 0.78 | 0.31 |
| Logistic Regression | 0.90 | 0.21 | 0.74 | 0.32 |
| Random Forest | 0.88 | 0.71 | 0.20 | 0.31 |

XGBoost en yüksek ROC-AUC ve recall'a sahip. Erken uyarıda kaçırılan
yangının maliyeti yanlış alarmdan çok daha yüksek, düşük precision bilinçli
bir tercih.

### Kalibrasyon: sıralama aynı, yüzdeler gerçekçi

`scale_pos_weight` (~30) recall'u artırıyor ama skorları şişiriyordu: test
setinde gerçek yangın oranı %3.4 iken ham modelin ortalama tahmini %21.2'ydi
(Aralık'ta "%54" gibi mesajlar buradan geliyordu). Resmi model artık
kalibre ediliyor: eğitim %64 → kalibrasyon %16 → test %20 (kronolojik),
XGBoost ilk dilimde eğitiliyor, isotonic regression ikinci dilimde skor →
gerçek oran eğrisini öğreniyor.

| Test seti | ROC-AUC | Brier ↓ | Ortalama tahmin (gerçek %3.40) |
|---|---|---|---|
| Ham XGBoost | 0.9103 | 0.0875 | %21.20 |
| **Kalibre** | **0.9099** | **0.0240** | **%3.08** |

Sıralama değişmedi (isotonic monoton), olasılık hatası (Brier) ~%73 düştü.
Güvenilirlik tablosunda en riskli %10'luk dilim için ham model %80 diyordu,
gerçekleşen %24'tü; kalibre model %23 diyor.

### Feature denemeleri (ablation): aynı model, aynı split, tek fark o grup

Her grup, bir taban sete **eklendiğinde** ne kazandırdığına göre ölçülüyor
(`evaluate_feature_group`). Kural: ROC-AUC en az **+0.002** artmıyorsa grup
resmi modele girmiyor. Nadir sınıfta (%3 yangın) pozitifleri öne çıkarma
gücünü daha hassas gösterdiği için PR-AUC (average precision) da raporlanıyor.
Ablation her 4 saatteki yeniden eğitimde tekrar çalışıyor; tablo 2026-12-11
ölçümü.

| Denenen grup | Taban | ROC-AUC olmadan → ile | PR-AUC farkı | Karar |
|---|---|---|---|---|
| Nüfus yoğunluğu (TÜİK 2021) | taban | 0.9000 → 0.9012 (+0.0012) | -0.0011 | ❌ Eklenmedi |
| Hava durumu (Open-Meteo, il merkezi) | taban | 0.9000 → **0.9088** (+0.0088) | +0.0289 | ✅ Resmi modelde |
| Komşu hücreler (dün + son 7 gün, 8 komşu) | taban + hava | 0.9088 → **0.9112** (+0.0024) | +0.0013 | ✅ Resmi modelde |
| Kuruluk (yağmursuz gün, 7/30 gün yağış, 7 gün sıcaklık) | taban + hava + komşu | 0.9112 → 0.9108 (-0.0004) | +0.0015 | ❌ Eklenmedi |
| Hafta sonu | taban + hava + komşu | 0.9112 → 0.9117 (+0.0005) | +0.0038 | ❌ Eklenmedi |

- **Hava durumu** "sıcak + kuru + rüzgarlı = yüksek risk" ilişkisini
  kazandırdı; en büyük kazanç PR-AUC'de.
- **Komşu hücreler:** yangın yayılır, tarımsal yakım bölgeseldir; hücrenin
  kendi geçmişi bunu göremez. Feature'lar sadece geçmiş günlere bakıyor
  (`shift(1)`); serving tarafı (`neighbor_features_as_of`) aynı tanımı
  kullanıyor ve bir test iki değerin eşit olduğunu doğruluyor.
- **Kuruluk** sezgisel olarak güçlü ama ölçümde katkısı yok. Olası neden:
  eğitimde sadece iki yaz var, 30 günlük pencereler "o yılın" desenini
  ezberletiyor; ayrıca FIRMS tespitlerinin çoğu takvime bağlı tarımsal
  yakım. Feature'lar panelde ve serving'de (forecast API `past_days=30`)
  hesaplanmaya devam ediyor, veri büyüdükçe ablation yeniden karar verecek.
- **Hafta sonu:** uydu her gün geçiyor ve tarımsal yakım haftalık ritim
  izlemiyor; ROC-AUC katkısı eşiğin altında (PR-AUC +0.0038, izlemeye değer).
- Negatif sonuçlar da bilinçli olarak tabloda: "denendi, ölçüldü, eklenmedi".

### Zaman Serisi: ~46.000 satır, kronolojik split

| Model | MAE |
|---|---|
| **Random Forest Regressor** | **0.940** |
| Linear Regression | 0.947 |
| XGBoost Regressor | 0.956 |

Farklar küçük; yine de sistematik karşılaştırma prensibiyle en iyisi seçildi.

### Anomali: z-score vs. Isolation Forest

Gerçek etiket olmadığı için doğruluk ölçülemiyor; iki yöntemin ne kadar
örtüştüğüne bakıldı (~42.900 satır, std tabanı eklenmeden önce):

| Yöntem | İşaretlenen anomali |
|---|---|
| z-score (her hücre kendi geçmişiyle) | 1.504 |
| Isolation Forest (tüm hücreler birlikte) | 1.406 |
| **Örtüşen** | **368 (~%25)** |

Düşük örtüşme, iki yöntemin farklı şeyler ölçtüğünü gösteriyor. z-score
resmi yöntem, çünkü yorumlanabilir ve her bölgeyi kendi normaliyle
karşılaştırıyor.

## Bilinen Sınırlamalar

- **Tahminler son tespit gününe dayanıyor.** Günlük özet sadece tespit olan
  günleri tutuyor; uzun süredir tespit olmayan bir bölgenin lag ve anomali
  değerleri o son güne ait. Dashboard ve asistan bunu açıkça belirtiyor.
- **Hava durumu il çözünürlüğünde.** Her hücre ilinin merkezindeki hava
  durumunu alıyor; büyük illerde (ör. Konya, Sivas) kıyı ile iç kesim arasındaki
  fark kayboluyor. Eğitim de böyle yapıldığı için tutarlı, ama ince değil.
- **Olasılık modelinin precision'ı düşük (~%20).** Yüksek recall bilinçli
  bir tercih; alarmların çoğunun yanlış alarm olabileceği bilinmeli.
  Gösterilen yüzdeler kalibre edildiği için gerçek oranlara yakın: kışın
  en riskli hücrelerde bile %10-20 civarı olması beklenen bir durum.
- **Asistanın cevapları koşudan koşuya değişebiliyor.** Eval skoru aynı
  kodla ±2 vaka oynayabiliyor; bazen bulduğu bir bilgiye rağmen "bulamadım"
  diyor (ör. rakım sorusu).
- **Kategori tuzakları:** "Yoğun dumanda nasıl hareket etmeliyim?" gibi
  vatandaş dilindeki ama cevabı profesyonel rehberde olan sorularda asistan
  bazen sadece halk dokümanlarında arıyor ve kısmi cevap veriyor.
- **Doküman kapsamı 7 PDF ile sınırlı.** AFAD yayınları ve güncel yönetmelik
  değişiklikleri henüz yok; olmayan bilgide asistan "bulamadım" diyor.
- **n8n bildirimi Mac açıkken çalışıyor.** n8n self-hosted (Docker); Mac
  08:00'de uykudaysa o günün mesajı gelmiyor, kaçırılan saat telafi edilmiyor.
  Kalıcı çözüm Adım 6'daki sunucuya taşımak.
- **Grid-il/ilçe eşleşmesi ve hava durumu yaklaşık.** Bir 0.25° hücre birden
  fazla ilçeyi kapsayabilir; isimler hücre merkezine en yakın birimden,
  hava durumu ise il temsil noktasından geliyor.

## Teknoloji Yığını

- **Veri:** NASA FIRMS API, Open-Meteo API (archive + forecast)
- **İşleme:** pandas, numpy, geopandas, shapely, geopy (Nominatim)
- **Modelleme:** scikit-learn, XGBoost
- **LLM / Agent:** OpenAI API (tool calling, model `OPENAI_MODEL` ile seçilir)
- **RAG:** pypdf, OpenAI `text-embedding-3-small`, Chroma
- **Eval:** kural tabanlı checker'lar (`evals/`), sonuçlar JSON
- **Dashboard:** Streamlit, folium, streamlit-folium
- **Test:** pytest (88 test, internetsiz çalışır)
- **Otomasyon:** GitHub Actions, Playwright (uyanık tutma), n8n (Docker) + Telegram Bot API

## Proje Yapısı

```
turkey-wildfire-detection/
├── data/
│   ├── raw/                  # FIRMS ham CSV'leri (canlı + geçmiş)
│   ├── processed/            # Günlük özet, tam panel, grid-il/ilçe eşleşmesi
│   ├── external/             # Nüfus yoğunluğu, il bazlı hava durumu
│   ├── docs/                 # RAG için 7 resmi PDF + KAYNAKLAR.md
│   └── vectorstore/          # Chroma indeksi (commit'li)
├── src/
│   ├── ingestion.py          # FIRMS'ten canlı veri çekme
│   ├── historical_backfill.py
│   ├── weather_backfill.py   # Artımlı hava durumu
│   ├── geocode_grid.py       # Grid hücrelerine il/ilçe isimleri
│   ├── features.py           # Temizlik, grid, özet, panel, hava durumu
│   ├── inference.py          # Tahmin katmanı (Streamlit'ten bağımsız)
│   ├── daily_summary.py      # n8n için günlük risk özeti JSON'u
│   ├── models/               # occurrence, classifier, forecaster, anomaly
│   ├── rag/
│   │   ├── ingest.py         # PDF okuma, sayfa/madde bazlı chunking, embedding, Chroma
│   │   └── retriever.py      # Kategori filtreli anlamsal arama
│   └── agent/
│       ├── tools.py          # Araç şemaları + güvenli çalıştırıcı
│       ├── agent.py          # Tool-calling döngüsü + sistem prompt'u
│       └── citations.py      # Kaynak doğrulama guardrail'i
├── dashboard/
│   ├── app.py                # Harita sekmesi + LLM özeti
│   └── chat.py               # Asistan sekmesi
├── evals/
│   ├── cases.jsonl           # 47 vakalık test seti
│   ├── retrieval_eval.py     # hit@k, MRR
│   ├── agent_eval.py         # 7 kural tabanlı kontrol, --ids, --rescore
│   └── results/              # Kıyas için saklanan sonuçlar
├── n8n/
│   ├── daily_risk_summary.json  # n8n workflow'u (içe aktarılabilir)
│   └── README.md             # Docker kurulumu, Telegram botu, içe aktarma
├── scripts/keep_awake.py     # Streamlit uygulamasını uyanık tutma
├── tests/                    # inference, anomaly, agent, ingestion, rag, evals, citations
├── notebooks/eda.ipynb
├── outputs/
│   ├── models/               # Resmi modeller (joblib)
│   └── daily_summary.json    # Yarın en riskli 10 bölge (n8n okuyor)
├── requirements.txt
└── requirements-dev.txt      # + pytest
```

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/pelsingunduz/Turkey_Wildfire_Detection.git
cd Turkey_Wildfire_Detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`.env` dosyası:

```
FIRMS_MAP_KEY=your_firms_key_here
OPENAI_API_KEY=your_openai_key_here
# OPENAI_MODEL=gpt-6-luna   # opsiyonel, varsayılan budur
```

FIRMS key: [ücretsiz kayıt](https://firms.modaps.eosdis.nasa.gov/api/map_key/).
OpenAI key: [platform.openai.com](https://platform.openai.com/api-keys).
OpenAI key yoksa harita yine çalışır (LLM özeti şablona düşer), ama Asistan
sekmesi çalışmaz. Open-Meteo key gerektirmez.

Repo güncel veri ve eğitilmiş modellerle geliyor, doğrudan başlatabilirsiniz:

```bash
streamlit run dashboard/app.py
```

Repo hazır bir doküman indeksiyle geliyor. PDF eklediyseniz ya da chunking'i
değiştirdiyseniz indeksi yeniden kurun (OpenAI key gerekir, birkaç kuruş):

```bash
python -m src.rag.ingest
```

Veriyi ve modelleri kendiniz güncellemek isterseniz:

```bash
python src/ingestion.py
python src/weather_backfill.py
python src/features.py
python src/models/occurrence.py
python src/models/classifier.py
python src/models/forecaster.py
python src/models/anomaly.py
```

Testler (ağa çıkmaz):

```bash
pip install -r requirements-dev.txt
pytest -q
```

Eval komutları için yukarıdaki [Değerlendirme](#-değerlendirme-eval) bölümüne bakın.

## Yol Haritası

- [x] Uçtan uca veri hattı + 4 model + dashboard
- [x] Tahmin katmanı (`src/inference.py`) ve testler
- [x] Tool-calling agent + Asistan sekmesi
- [x] **RAG:** 7 resmi dokümanla "ne yapmalıyım?" sorularına kaynaklı cevap (Chroma)
- [x] **Eval:** 47 vakalık test seti, retrieval + agent ölçümü, prompt v1 → v3 (31/47 → 45/47)
- [x] Mevzuat için madde bazlı chunking ve kaynak doğrulama guardrail'i
- [ ] Eval'i her değişiklikte 3 kez koşup ortalama almak (LLM değişkenliği)
- [x] **n8n:** Her sabah Telegram'a günlük risk özeti (self-hosted, ücretsiz)
- [ ] **Servisleştirme:** FastAPI + Docker, Langfuse ile LLM izleme, pgvector
- [ ] Olasılık eşiğinin (şu an 0.5) precision/recall dengesine göre ayarlanması

## Ekran Görüntüleri

<img width="1145" height="603" alt="Harita görünümü" src="https://github.com/user-attachments/assets/7af7bda4-44df-4723-94ba-472e7ad9063d" />
<img width="1139" height="601" alt="Bölge detayı" src="https://github.com/user-attachments/assets/1cba0552-e300-4b42-913a-456dec82be83" />
