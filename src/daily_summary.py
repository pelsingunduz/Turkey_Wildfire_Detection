"""
Günlük risk özeti -- n8n'in (ve ileride başka tüketicilerin) okuyacağı küçük JSON.

Neden ayrı bir dosya: n8n modeli kendisi çalıştırmıyor, sadece "postacı".
Tahmini GitHub Actions pipeline'ı zaten 4 saatte bir hesaplıyor; bu script
o tahminin en önemli kısmını (yarın en riskli 10 bölge) sade bir JSON'a
yazıyor. n8n bu dosyayı raw.githubusercontent.com adresinden okuyup
Telegram'a gönderiyor. Böylece n8n tarafında Python, model ya da API key
gerekmiyor.

Çalıştırma (repo kökünden):
    python -m src.daily_summary
Çıktı:
    outputs/daily_summary.json
"""

import json
import os

import pandas as pd

from src.inference import TIMEZONE, get_top_risk_regions

SUMMARY_PATH = "outputs/daily_summary.json"
TOP_N = 10
# Bir ilçe birden fazla 0.25° hücreye yayılabiliyor; aynı ismi tekrar göstermemek
# için daha fazla hücre alıp isim bazında tekilleştiriyoruz.
CANDIDATE_N = 30


def unique_by_name(regions, n):
    """Aynı display_name'e sahip hücrelerden sadece ilkini (en yüksek olasılıklı) tutar.

    regions zaten olasılığa göre azalan sıralı geldiği için ilk görülen en yüksek olandır."""
    seen, unique = set(), []
    for r in regions:
        if r["display_name"] not in seen:
            seen.add(r["display_name"])
            unique.append(r)
    return unique[:n]


def build_summary(regions, generated_at):
    """get_top_risk_regions çıktısını n8n'in kolay okuyacağı sade bir sözlüğe çevirir.

    Saf fonksiyon: ağa, modele ya da dosyaya dokunmuyor, bu yüzden test etmesi kolay.
    - fire_probability (0-1) mesajda doğrudan kullanılsın diye yüzdeye çevrilir.
    - weather_used tüm bölgeler için aynı (inference'taki adillik kuralı), o
      yüzden tek bir üst alan olarak taşınır; n8n mesaja not düşebilsin diye.
    """
    return {
        "generated_at": generated_at,
        "target_date": regions[0]["target_date"] if regions else None,
        "weather_used": all(r["weather_used"] for r in regions) if regions else False,
        "regions": [
            {
                "rank": i,
                "province": r["province"],
                "district": r["district"],
                "display_name": r["display_name"],
                "probability_pct": round(r["fire_probability"] * 100, 1),
            }
            for i, r in enumerate(regions, start=1)
        ],
    }


def write_summary(summary, path=SUMMARY_PATH):
    """ensure_ascii=False: Türkçe karakterler (Muğla, İzmir) \\u kaçışı olmadan yazılsın."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main():
    regions = unique_by_name(get_top_risk_regions(n=CANDIDATE_N), TOP_N)
    generated_at = pd.Timestamp.now(tz=TIMEZONE).isoformat(timespec="minutes")
    summary = build_summary(regions, generated_at)
    write_summary(summary)
    print(f"{SUMMARY_PATH} yazıldı: {len(summary['regions'])} bölge, "
          f"hedef gün {summary['target_date']}, hava durumu {'var' if summary['weather_used'] else 'yok'}")


if __name__ == "__main__":
    main()
