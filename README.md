# 🔥 Türkiye Orman Yangını Erken Tespit Sistemi

🔗 **Canlı demo:** [turkiyeormanyanginitespiti.streamlit.app](https://turkiyeormanyanginitespiti.streamlit.app/)
📍 **Yol haritası:** [Turkey Wildfire Detection Roadmap](https://github.com/users/pelsingunduz/projects/2/views/1)

NASA FIRMS uydu verisi ve Open-Meteo hava durumuyla beslenen, Türkiye
genelinde orman yangını riskini **dört makine öğrenmesi modeliyle** analiz
eden uçtan uca bir sistem. Sonuçlar bir harita dashboard'unda gösteriliyor
ve **tool calling kullanan bir LLM asistanına** Türkçe soru sorularak da
sorgulanabiliyor.

> "Antalya'da yarın yangın riski en yüksek yerler neresi?"
> "Fethiye'de son durum ne?"

Asistan bu sorulara cevabı uydurmuyor: modelleri çalıştıran fonksiyonları
çağırıyor ve sadece onların döndürdüğü sayılarla cevap veriyor.

## Neler Yapıyor?

| Bileşen | Soru | Model |
|---|---|---|
| Yangın olasılığı | Bu bölgede yarın yangın olur mu? | XGBoost (hava durumu dahil) |
| Risk sınıflandırma | Tespit edilen yangının şiddeti düşük/orta/yüksek mi? | XGBoost |
| Zaman serisi | Bir sonraki gün kaç sıcak nokta beklenir? | Random Forest Regressor |
| Anomali tespiti | Bu bölge kendi geçmişine göre sıra dışı mı? | z-score (std tabanlı) |
| Asistan (agent) | Doğal dildeki soruyu doğru araçlarla cevaplamak | OpenAI tool calling |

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
        ├──────────────────────────────┐
        ▼                              ▼
AGENT (src/agent/)              DASHBOARD (Streamlit)
  OpenAI tool calling             🗺️ Harita: bölge seç, 4 panel + LLM özeti
  3 araç, en fazla 6 adım         💬 Asistan: sohbet arayüzü (agent'ı çağırır)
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

**Döngü** (`src/agent/agent.py`):

1. Kullanıcının sorusu, sistem prompt'u ve sohbet geçmişiyle LLM'e gider.
2. LLM bir araç çağırmak isterse araç çalıştırılır, sonucu JSON olarak LLM'e geri verilir.
3. LLM cevabı yazana kadar bu tekrar eder, en fazla `MAX_STEPS = 6` kez.

**Güvenlik ve doğruluk kuralları:**

- **Sayılar sadece araçlardan gelir.** Sistem prompt'u, LLM'in kendi
  bildiği ya da tahmin ettiği bir sayıyı yazmasını yasaklıyor.
- **Araç whitelist'i:** LLM sadece tanımlı üç fonksiyonu çağırabiliyor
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
- **Konu dışı sorular** kibarca reddediliyor.

**Testler** (`tests/test_agent.py`): Gerçek API yerine sahte bir
`FakeClient` enjekte ediliyor, böylece döngünün araç çağırma, hata yönetimi
ve adım sınırı davranışı internetsiz ve ücretsiz test ediliyor.

Komut satırından da kullanılabiliyor:

```bash
python -m src.agent.agent "Antalya'da yarın en riskli yerler neresi?"
```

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
5. Veri ve modeller repoya commit'lenir.
6. Streamlit Community Cloud'daki uygulama ziyaret edilerek uyanık tutulur
   (ücretsiz katman 12 saat trafiksiz kalan uygulamayı uyutuyor).

API key'ler GitHub Secrets / Streamlit Secrets üzerinden geliyor, kodda
hiçbir yerde açık değil.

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
  Sadece konum, takvim, geçmiş oranlar ve hava durumu kullanılıyor.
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

- **Hava durumu, eğitimdekiyle aynı şekilde:** Eğitim il bazlı archive
  verisiyle yapıldığı için tahminde de il bazlı forecast kullanılıyor
  (training/serving skew yok). İstekler 100 konumluk gruplar halinde ve her
  grup 2 kez yeniden deneniyor.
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
| **XGBoost** | **0.92** | 0.20 | 0.77 | 0.32 |
| Logistic Regression | 0.90 | 0.23 | 0.71 | 0.35 |
| Random Forest | 0.88 | 0.71 | 0.24 | 0.36 |

XGBoost en yüksek ROC-AUC ve recall'a sahip. Erken uyarıda kaçırılan
yangının maliyeti yanlış alarmdan çok daha yüksek, düşük precision bilinçli
bir tercih.

### Feature denemeleri: aynı model, aynı split, tek fark o feature

| Denenen feature | Olmadan | İle | Karar |
|---|---|---|---|
| Nüfus yoğunluğu (TÜİK 2021) | 0.9135 | 0.9129 | ❌ Eklenmedi |
| Hava durumu (Open-Meteo) | 0.9135 | **0.9183** | ✅ Resmi modelde |

Nüfus yoğunluğu modeli iyileştirmedi; deneme kodu
(`evaluate_population_density_impact`) "denendi, ölçüldü, eklenmedi"
kararının kanıtı olarak korunuyor. Hava durumu ise "sıcak + kuru + rüzgarlı
= yüksek risk" ilişkisini modele kazandırdı.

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
- **Türkiye geneli sıralamada hava durumu eksik kalabilir.** ~1300 konum,
  Open-Meteo'nun ücretsiz kotasını aşabiliyor; bu durumda adalet kuralı
  gereği hava durumu hiç kullanılmıyor. İl bazlı sorgularda sorun yok.
- **Olasılık modelinin precision'ı düşük (~%20).** Yüksek recall bilinçli
  bir tercih; alarmların çoğunun yanlış alarm olabileceği bilinmeli.
- **Grid-il/ilçe eşleşmesi ve hava durumu yaklaşık.** Bir 0.25° hücre birden
  fazla ilçeyi kapsayabilir; isimler hücre merkezine en yakın birimden,
  hava durumu ise il temsil noktasından geliyor.

## Teknoloji Yığını

- **Veri:** NASA FIRMS API, Open-Meteo API (archive + forecast)
- **İşleme:** pandas, numpy, geopandas, shapely, geopy (Nominatim)
- **Modelleme:** scikit-learn, XGBoost
- **LLM / Agent:** OpenAI API (tool calling, model `OPENAI_MODEL` ile seçilir)
- **Dashboard:** Streamlit, folium, streamlit-folium
- **Test:** pytest (28 test, internetsiz çalışır)
- **Otomasyon:** GitHub Actions

## Proje Yapısı

```
turkey-wildfire-detection/
├── data/
│   ├── raw/                  # FIRMS ham CSV'leri (canlı + geçmiş)
│   ├── processed/            # Günlük özet, tam panel, grid-il/ilçe eşleşmesi
│   └── external/             # Nüfus yoğunluğu, il bazlı hava durumu
├── src/
│   ├── ingestion.py          # FIRMS'ten canlı veri çekme
│   ├── historical_backfill.py
│   ├── weather_backfill.py   # Artımlı hava durumu
│   ├── geocode_grid.py       # Grid hücrelerine il/ilçe isimleri
│   ├── features.py           # Temizlik, grid, özet, panel, hava durumu
│   ├── inference.py          # Tahmin katmanı (Streamlit'ten bağımsız)
│   ├── models/               # occurrence, classifier, forecaster, anomaly
│   └── agent/
│       ├── tools.py          # Araç şemaları + güvenli çalıştırıcı
│       └── agent.py          # Tool-calling döngüsü + sistem prompt'u
├── dashboard/
│   ├── app.py                # Harita sekmesi + LLM özeti
│   └── chat.py               # Asistan sekmesi
├── tests/                    # inference, anomaly, agent, ingestion
├── notebooks/eda.ipynb
├── outputs/models/           # Resmi modeller (joblib)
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

## Yol Haritası

- [x] Uçtan uca veri hattı + 4 model + dashboard
- [x] Tahmin katmanı (`src/inference.py`) ve testler
- [x] Tool-calling agent + Asistan sekmesi
- [ ] **RAG:** OGM ve AFAD dokümanlarıyla "ne yapmalıyım?" sorularına kaynaklı cevap (Chroma → pgvector)
- [ ] **Eval:** 50-100 soruluk test seti, araç seçimi ve cevap doğruluğu ölçümü
- [ ] **n8n:** Her sabah Telegram'a günlük risk özeti
- [ ] **Servisleştirme:** FastAPI + Docker, Langfuse ile LLM izleme
- [ ] Olasılık eşiğinin (şu an 0.5) precision/recall dengesine göre ayarlanması

## Ekran Görüntüleri

<img width="1145" height="603" alt="Harita görünümü" src="https://github.com/user-attachments/assets/7af7bda4-44df-4723-94ba-472e7ad9063d" />
<img width="1139" height="601" alt="Bölge detayı" src="https://github.com/user-attachments/assets/1cba0552-e300-4b42-913a-456dec82be83" />
