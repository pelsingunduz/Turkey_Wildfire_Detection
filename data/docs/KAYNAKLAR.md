# RAG Dokümanları ve Kaynakları

Asistanın bilgi sorularında kullandığı dokümanlar. Hepsi kamuya açık
yayınlardır; burada sadece arama ve kaynak gösterme amacıyla tutulur.
Kategoriler `src/rag/ingest.py` içindeki `DOC_CATEGORIES` ile aynıdır.

| Dosya | Kurum | Kategori | Kaynak |
|---|---|---|---|
| `wwf_yangin_aninda.pdf` | WWF Türkiye | halk | https://wwftr.awsassets.panda.org/downloads/yang-nan-ndayap-lacaklarafi-.pdf |
| `hacettepe_halk.pdf` | Hacettepe Üniv. Halk Sağlığı | halk | https://halksagligi.hacettepe.edu.tr/duyurular/halkayonelik/orman_yangin.pdf |
| `ogm_sondurme.pdf` | Orman Genel Müdürlüğü | profesyonel | https://www.ogm.gov.tr/tr/e-kutuphane-sitesi/EgitimDokumanlari/Orman%20Yang%C4%B1nlar%C4%B1yla%20M%C3%BCcadele/Orman%20ve%20K%C4%B1rsal%20Alan%20Yang%C4%B1nlar%C4%B1n%C4%B1n%20S%C3%B6nd%C3%BCr%C3%BClmesi.pdf |
| `csgb_rehber.pdf` | Çalışma ve Sosyal Güvenlik Bakanlığı | profesyonel | https://csgb.gov.tr/Media/epjnvaii/orman-yangını-ile-mücadele-rehberi.pdf |
| `orman_kanunu.pdf` | 6831 sayılı Orman Kanunu | mevzuat | https://www.mevzuat.gov.tr |
| `yangin_yonetmelik.pdf` | Orman Yangınlarıyla Mücadele Çalışmaları Hakkında Yönetmelik (RG 05.09.2026) | mevzuat | https://www.mevzuat.gov.tr |
| `mgm_orman_yangin.pdf` | Meteoroloji Genel Müdürlüğü | bilimsel | https://mgm.gov.tr/FILES/genel/makale/ormanyangin.pdf |

Yeni bir doküman eklerken: PDF'i bu klasöre koy, `DOC_CATEGORIES`'e ekle,
bu tabloya bir satır yaz ve `python -m src.rag.ingest` ile indeksi yeniden kur.
