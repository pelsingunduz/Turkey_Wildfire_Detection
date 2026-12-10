import pandas as pd
import geopandas as gpd
import requests
from shapely.geometry import Point
import glob


def load_raw_files(pattern="data/raw/firms_*.csv"):
    raw_files = glob.glob(pattern)
    dfs = []
    for file in raw_files:
        df = pd.read_csv(file)
        if len(df) > 0:
            dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    print(f"[load_raw_files] {len(raw_files)} dosya, {len(combined)} satır")
    return combined


def remove_duplicates(df):
    before = len(df)
    df_clean = df.drop_duplicates(subset=['latitude', 'longitude', 'acq_date', 'acq_time'], keep='first')
    print(f"[remove_duplicates] {before} -> {len(df_clean)} satır")
    return df_clean


def filter_turkey_boundary(df):
    turkey_boundary = gpd.read_file("https://raw.githubusercontent.com/johan/world.geo.json/master/countries/TUR.geo.json")
    geometry = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
    points_gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    filtered = gpd.sjoin(points_gdf, turkey_boundary, how="inner", predicate="within")
    result = filtered[df.columns].reset_index(drop=True)
    print(f"[filter_turkey_boundary] {len(df)} -> {len(result)} satır")
    return result


def fix_datetime(df):
    df = df.copy()
    time_str = df['acq_time'].astype(str).str.zfill(4)
    hour = time_str.str[:2]
    minute = time_str.str[2:]
    dt_utc = pd.to_datetime(df['acq_date'] + ' ' + hour + ':' + minute, format='%Y-%m-%d %H:%M')
    df['acq_datetime_tr'] = dt_utc.dt.tz_localize('UTC').dt.tz_convert('Europe/Istanbul')
    print(f"[fix_datetime] tamamlandı")
    return df


def assign_grid(df, grid_size=0.25):
    df = df.copy()
    df['grid_lat'] = (df['latitude'] / grid_size).apply(lambda x: int(x)) * grid_size
    df['grid_lon'] = (df['longitude'] / grid_size).apply(lambda x: int(x)) * grid_size
    df['grid_id'] = df['grid_lat'].astype(str) + '_' + df['grid_lon'].astype(str)
    print(f"[assign_grid] tamamlandı, {df['grid_id'].nunique()} benzersiz hücre")
    return df


def build_daily_summary(df):
    df = df.copy()
    df['date'] = df['acq_datetime_tr'].dt.date
    summary = df.groupby(['grid_id', 'grid_lat', 'grid_lon', 'date']).agg(
        fire_count=('latitude', 'count'),
        avg_brightness=('bright_ti4', 'mean'),
        avg_frp=('frp', 'mean'),
        max_frp=('frp', 'max')
    ).reset_index()
    print(f"[build_daily_summary] {len(summary)} satır (bölge x gün kombinasyonu)")
    return summary


# ---------------------------------------------------------------------------
# Yangın OLASILIĞI modeli için: tam panel (grid x takvim günü)
#
# build_daily_summary() sadece en az 1 tespit olan grid-gün kombinasyonlarını
# üretir; yangınsız günler tabloda hiç yer almaz. "Yarın bu hücrede yangın
# çıkar mı?" sorusuna cevap verebilmek için, yangın OLMAYAN günlerin de
# (fire_count=0 ile) veri setinde bulunması gerekir.
#
# ÖNEMLİ: avg_brightness/avg_frp/max_frp gibi "ancak tespit olduğunda ölçülen"
# feature'lar bu panelde YOK -- bunları olasılık modelinde kullanmak target
# leakage olurdu (bir ölçüm varsa zaten yangın var demektir). Bunun yerine
# sadece geçmişe dayalı (lag/rolling) ve takvimsel feature'lar kullanılır.
# ---------------------------------------------------------------------------

TURKEY_AVERAGE_POPULATION_DENSITY = 112  # TÜİK 2025 ADNKS, km² başına kişi -- sınır ötesi/bilinmeyen il için varsayılan


def add_population_density(panel, grid_location_path="data/processed/grid_location_names.csv",
                            density_path="data/external/il_population_density.csv"):
    """Her grid hücresine, bulunduğu ilin nüfus yoğunluğunu (km² başına kişi) ekler.
    İNSAN KAYNAKLI RİSK FAKTÖRÜ: nüfus yoğunluğu yüksek bölgelerde hem yangın
    çıkma ihtimali (insan kaynaklı tutuşma -- mangal, sigara, kundaklama vb.)
    hem de müdahale hızı farklılaşabilir. Statik bir feature'dır (günden güne
    değişmez), bu yüzden hem eğitim panelinde hem serving'de aynı şekilde
    eklenir.
    Sınır ötesi ya da eşleşmeyen iller için (örn. Suriye, Yunanistan taraflı
    hücreler) Türkiye geneli ortalaması kullanılır -- bu hücreler zaten
    azınlıkta ve kesin bir değer bilinmiyor."""
    locations = pd.read_csv(grid_location_path)[['grid_id', 'province']]
    density = pd.read_csv(density_path)

    panel = panel.merge(locations, on='grid_id', how='left')
    panel = panel.merge(density, on='province', how='left')
    panel['population_density'] = panel['population_density'].fillna(TURKEY_AVERAGE_POPULATION_DENSITY)
    panel = panel.drop(columns=['province'])

    print(f"[add_population_density] tamamlandı, "
          f"{panel['population_density'].eq(TURKEY_AVERAGE_POPULATION_DENSITY).sum()} hücre varsayılan ortalamayı kullanıyor")
    return panel


WEATHER_FEATURE_COLUMNS = ['temp_max', 'precip_sum', 'wind_speed_max', 'wind_direction_dominant']


def add_weather_features(panel, grid_location_path="data/processed/grid_location_names.csv",
                          weather_path="data/external/weather_by_province.csv"):
    """Her grid hücresine, bulunduğu ilin o günkü hava durumunu (sıcaklık, yağış,
    rüzgar hızı, rüzgar yönü) ekler. SENSÖR FÜZYONU: uydu verisine (FIRMS) ek
    olarak meteorolojik veri katmanı -- sıcak+kuru+rüzgarlı koşullar klasik
    yüksek yangın riski göstergeleridir.
    Nüfus yoğunluğundan farklı olarak fallback'e nadiren ihtiyaç duyulur (hava
    durumu her koordinat için mevcuttur); yine de eksik kalan kombinasyonlar
    (örn. API hatası nedeniyle) o tarihin iller arası ortalamasıyla doldurulur."""
    locations = pd.read_csv(grid_location_path)[['grid_id', 'province']]
    weather = pd.read_csv(weather_path)
    weather['date'] = pd.to_datetime(weather['date']).dt.strftime('%Y-%m-%d')

    panel = panel.copy()
    panel['_date_str'] = pd.to_datetime(panel['date']).dt.strftime('%Y-%m-%d')
    panel = panel.merge(locations, on='grid_id', how='left')
    panel = panel.merge(
        weather, left_on=['province', '_date_str'], right_on=['province', 'date'],
        how='left', suffixes=('', '_weather')
    )

    daily_avg = weather.groupby('date')[WEATHER_FEATURE_COLUMNS].mean()
    for col in WEATHER_FEATURE_COLUMNS:
        missing = panel[col].isna()
        if missing.any():
            panel.loc[missing, col] = panel.loc[missing, '_date_str'].map(daily_avg[col])

    drop_cols = ['province', '_date_str']
    if 'date_weather' in panel.columns:
        drop_cols.append('date_weather')
    panel = panel.drop(columns=drop_cols)

    missing_total = panel[WEATHER_FEATURE_COLUMNS].isna().sum().sum()
    print(f"[add_weather_features] tamamlandı, {missing_total} eksik değer kaldı (ortalamayla doldurulamayan)")
    return panel


def build_full_panel(with_grid_df, daily_summary_df):
    """Her grid hücresi x her takvim günü kombinasyonunu içeren tam panel oluşturur.
    Yangın olmayan gün/hücre çiftlerinde fire_count=0 olur.

    Not: Sadece 3 yıllık veri setinde EN AZ BİR KEZ tespit edilmiş grid hücreleri
    kullanılır (Türkiye'nin tamamı değil) -- bu, projenin basit tutulma
    prensibiyle uyumlu bir kapsam sınırlamasıdır."""
    grid_cells = with_grid_df[['grid_id', 'grid_lat', 'grid_lon']].drop_duplicates()
    all_dates = pd.date_range(
        start=with_grid_df['acq_datetime_tr'].dt.date.min(),
        end=with_grid_df['acq_datetime_tr'].dt.date.max(),
        freq='D'
    ).date

    # Cross join: her hücre x her gün
    grid_cells['_key'] = 1
    dates_df = pd.DataFrame({'date': all_dates, '_key': 1})
    panel = grid_cells.merge(dates_df, on='_key').drop(columns='_key')

    panel = panel.merge(
        daily_summary_df[['grid_id', 'date', 'fire_count']],
        on=['grid_id', 'date'],
        how='left'
    )
    panel['fire_count'] = panel['fire_count'].fillna(0).astype(int)
    panel['fire_occurred'] = (panel['fire_count'] > 0).astype(int)

    print(f"[build_full_panel] {len(grid_cells)} hücre x {len(all_dates)} gün = {len(panel)} satır")
    print(f"[build_full_panel] Yangın oranı: {panel['fire_occurred'].mean():.2%}")
    return panel


def add_calendar_features(panel):
    """Ay ve yılın günü gibi mevsimsel feature'lar ekler.
    Türkiye'de yangın mevsimi yaz aylarında yoğunlaştığı için bunlar güçlü
    bir sinyal olması beklenir."""
    panel = panel.copy()
    panel['date'] = pd.to_datetime(panel['date'])
    panel['month'] = panel['date'].dt.month
    panel['day_of_year'] = panel['date'].dt.dayofyear
    panel['is_summer'] = panel['month'].isin([6, 7, 8]).astype(int)
    print(f"[add_calendar_features] tamamlandı")
    return panel


def add_occurrence_lag_features(panel):
    """Geçmişe dayalı (leakage'sız) feature'lar ekler.
    shift(1) ile bugün HARİÇ tutulur -- rolling pencere de shift edilmiş
    seri üzerinden hesaplanır, yani bugünün kendisi asla feature'a sızmaz."""
    panel = panel.copy()
    panel = panel.sort_values(['grid_id', 'date']).reset_index(drop=True)

    shifted = panel.groupby('grid_id')['fire_occurred'].shift(1)
    panel['lag_1_occurred'] = shifted

    panel['rolling_7_occurrence_rate'] = (
        panel.groupby('grid_id')['fire_occurred']
        .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
    )
    panel['rolling_30_occurrence_rate'] = (
        panel.groupby('grid_id')['fire_occurred']
        .transform(lambda x: x.shift(1).rolling(window=30, min_periods=1).mean())
    )

    print(f"[add_occurrence_lag_features] tamamlandı")
    return panel


def fetch_forecast_weather(lat, lon, target_date):
    """SERVING zamanı için YARININ hava durumu tahminini Open-Meteo'nun CANLI
    tahmin API'sinden çeker (archive API geçmişi kapsar, yarın için işe
    yaramaz -- bu yüzden farklı bir endpoint: api.open-meteo.com/v1/forecast).

    Başarısız olursa None döner -- XGBoost eksik (NaN) değerleri doğal olarak
    işleyebildiği için bu durumda tahmin yine de yapılabilir, sadece hava
    durumu sinyali olmadan (bkz. dashboard/app.py'daki kullanım)."""
    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "daily": "temperature_2m_max,precipitation_sum,wind_speed_10m_max,wind_direction_10m_dominant",
                "timezone": "Europe/Istanbul",
                "forecast_days": 3,
            },
            timeout=10,
        )
        if response.status_code != 200:
            return None
        data = response.json().get("daily", {})
        target_str = target_date.strftime('%Y-%m-%d')
        if target_str not in data.get("time", []):
            return None
        idx = data["time"].index(target_str)
        return {
            'temp_max': data["temperature_2m_max"][idx],
            'precip_sum': data["precipitation_sum"][idx],
            'wind_speed_max': data["wind_speed_10m_max"][idx],
            'wind_direction_dominant': data["wind_direction_10m_dominant"][idx],
        }
    except requests.exceptions.RequestException:
        return None


def fetch_forecast_weather_batch(coords, target_date, batch_size=100):
    """fetch_forecast_weather'ın çok konumlu versiyonu: Open-Meteo tek istekte
    virgülle ayrılmış birden fazla koordinatı kabul ediyor. Tüm Türkiye'yi
    (~1300 grid hücresi) taramak için ~1300 yerine ~13 istek atılır.

    coords: [(lat, lon), ...]. Aynı sırada, her konum için hava durumu
    sözlüğü ya da (o konum/batch başarısız olursa) None döner."""
    target_str = target_date.strftime('%Y-%m-%d')
    results = [None] * len(coords)
    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        payload = None
        for _attempt in range(2):  # başarısız olursa bir kez daha dene
            try:
                response = requests.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": ",".join(str(round(lat, 4)) for lat, _ in chunk),
                        "longitude": ",".join(str(round(lon, 4)) for _, lon in chunk),
                        "daily": "temperature_2m_max,precipitation_sum,wind_speed_10m_max,wind_direction_10m_dominant",
                        "timezone": "Europe/Istanbul",
                        "forecast_days": 3,
                    },
                    timeout=30,
                )
                if response.status_code == 200:
                    payload = response.json()
                    break
            except requests.exceptions.RequestException:
                pass
        if payload is None:
            continue
        # Tek konum gönderilirse API liste yerine tek nesne döndürüyor
        if isinstance(payload, dict):
            payload = [payload]
        for offset, location in enumerate(payload):
            data = location.get("daily", {})
            if target_str not in data.get("time", []):
                continue
            idx = data["time"].index(target_str)
            results[start + offset] = {
                'temp_max': data["temperature_2m_max"][idx],
                'precip_sum': data["precipitation_sum"][idx],
                'wind_speed_max': data["wind_speed_10m_max"][idx],
                'wind_direction_dominant': data["wind_direction_10m_dominant"][idx],
            }
    return results


def build_latest_occurrence_features(daily_summary_df, grid_id, grid_lat, grid_lon,
                                      as_of_date=None, window_days=30, fetch_weather=True,
                                      weather_lat=None, weather_lon=None):
    """SERVING (dashboard) zamanı için: tek bir grid hücresi için YARININ yangın
    olasılığı tahmininde kullanılacak feature'ları, 1.4M satırlık tam paneli
    diske kaydetmeden/yüklemeden hesaplar.

    Bu, forecaster.py/anomaly.py'ın dashboard'da zaten yaptığı "eğitim ile
    serving'i ayırma" prensibinin occurrence modeli için karşılığıdır --
    full_panel_daily.csv büyük olduğu için (.gitignore'da) deploy edilen
    ortamda bulunmayabilir; bu fonksiyon yalnızca küçük daily_grid_summary.csv'yi
    kullanarak aynı feature'ları anlık üretir.

    as_of_date: 'bugün' kabul edilecek tarih (varsayılan: veri setindeki en
    son tarih). Tahmin, as_of_date + 1 gün için yapılır.
    fetch_weather: False ise canlı hava durumu API'sine gidilmez, hava durumu
    feature'ları boş (NaN) kalır (testler ve çevrimdışı kullanım için).
    weather_lat/weather_lon: hava durumunun sorulacağı nokta. Eğitim verisi il
    merkezinin hava durumuyla üretildiği için çağıran taraf burada ilin merkezini
    verir (bkz. inference.province_weather_points). Verilmezse hücre merkezi.
    """
    daily_summary_df = daily_summary_df.copy()
    daily_summary_df['date'] = pd.to_datetime(daily_summary_df['date'])

    if as_of_date is None:
        as_of_date = daily_summary_df['date'].max()
    as_of_date = pd.to_datetime(as_of_date)
    target_date = as_of_date + pd.Timedelta(days=1)

    window_start = as_of_date - pd.Timedelta(days=window_days - 1)
    window_dates = pd.DataFrame({'date': pd.date_range(window_start, as_of_date, freq='D')})

    grid_history = daily_summary_df[daily_summary_df['grid_id'] == grid_id][['date', 'fire_count']]
    window_df = window_dates.merge(grid_history, on='date', how='left')
    window_df['fire_count'] = window_df['fire_count'].fillna(0)
    window_df['fire_occurred'] = (window_df['fire_count'] > 0).astype(int)

    lag_1_occurred = window_df.iloc[-1]['fire_occurred']
    rolling_7 = window_df.tail(7)['fire_occurred'].mean()
    rolling_30 = window_df.tail(30)['fire_occurred'].mean()

    features = pd.DataFrame([{
        'grid_lat': grid_lat,
        'grid_lon': grid_lon,
        'month': target_date.month,
        'day_of_year': target_date.dayofyear,
        'is_summer': int(target_date.month in [6, 7, 8]),
        'lag_1_occurred': lag_1_occurred,
        'rolling_7_occurrence_rate': rolling_7,
        'rolling_30_occurrence_rate': rolling_30,
    }])
    features = add_population_density(features.assign(grid_id=grid_id))
    features = features.drop(columns=['grid_id'])

    if weather_lat is None or weather_lon is None:
        weather_lat, weather_lon = grid_lat, grid_lon
    weather = fetch_forecast_weather(weather_lat, weather_lon, target_date) if fetch_weather else None
    for col in WEATHER_FEATURE_COLUMNS:
        features[col] = weather[col] if weather else None

    return features, target_date


def run_occurrence_panel_pipeline():
    """Yangın olasılığı modeli için ayrı, tam panel pipeline'ı.
    Mevcut run_pipeline()'dan (şiddet/anomali modelleri için) bağımsızdır --
    daily_grid_summary.csv'ye dokunmaz."""
    raw = load_raw_files()
    clean = remove_duplicates(raw)
    turkey_only = filter_turkey_boundary(clean)
    with_time = fix_datetime(turkey_only)
    with_grid = assign_grid(with_time)
    daily_summary = build_daily_summary(with_grid)

    # daily_summary'nin 'date' sütunu datetime.date, panel de aynı tipte olmalı
    panel = build_full_panel(with_grid, daily_summary)
    panel = add_population_density(panel)
    panel = add_weather_features(panel)
    panel = add_calendar_features(panel)
    panel = add_occurrence_lag_features(panel)

    # İlk satırlar (lag_1_occurred NaN) kullanılamaz -- her hücrenin ilk günü
    panel_clean = panel.dropna(subset=['lag_1_occurred']).reset_index(drop=True)
    print(f"[run_occurrence_panel_pipeline] Modelde kullanılabilir: {len(panel_clean)} / {len(panel)} satır")

    panel_clean.to_csv("data/processed/full_panel_daily.csv", index=False)
    print("[run_occurrence_panel_pipeline] Kaydedildi: data/processed/full_panel_daily.csv")
    return panel_clean


def run_pipeline():
    raw = load_raw_files()
    clean = remove_duplicates(raw)
    turkey_only = filter_turkey_boundary(clean)
    with_time = fix_datetime(turkey_only)
    with_grid = assign_grid(with_time)
    daily_summary = build_daily_summary(with_grid)

    daily_summary.to_csv("data/processed/daily_grid_summary.csv", index=False)
    print("[run_pipeline] Kaydedildi: data/processed/daily_grid_summary.csv")
    return daily_summary


if __name__ == "__main__":
    run_pipeline()
    run_occurrence_panel_pipeline()