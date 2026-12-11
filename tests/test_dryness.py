import pandas as pd
import pytest

from src.features import DRYNESS_FEATURE_COLUMNS, dryness_features, weather_for_target


def _series(precips, temps=None):
    dates = pd.date_range('2026-07-01', periods=len(precips))
    temps = temps or [30.0] * len(precips)
    return pd.DataFrame({'date': dates, 'temp_max': temps, 'precip_sum': precips})


def test_days_since_rain_counts_from_last_rainy_day():
    # 0.5 mm yağmur sayılmaz (eşik 1 mm); 2. gün (index 1) son yağmurlu gün
    out = dryness_features(_series([0.0, 5.0, 0.5, 0.0, 0.0]))
    assert out['days_since_rain'].tolist() == [30, 0, 1, 2, 3]


def test_rolling_windows_use_only_past_and_current_days():
    out = dryness_features(_series([1.0] * 10, temps=[float(t) for t in range(10)]))
    assert out['precip_7d'].iloc[2] == 3.0            # serinin başında pencere kısa
    assert out['precip_7d'].iloc[-1] == 7.0
    assert out['precip_30d'].iloc[-1] == 10.0
    assert out['temp_max_7d_mean'].iloc[-1] == pytest.approx(sum(range(3, 10)) / 7)


def test_serving_dryness_matches_training():
    """Training/serving skew testi: forecast API yanıtından (past_days ile gelen
    geçmiş + hedef gün) hesaplanan kuruluk, eğitimdeki dryness_features ile aynı olmalı.
    Hedef günden SONRAKİ tahmin günleri sonucu etkilememeli."""
    precips = [0.0, 3.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 0.2, 0.0]
    temps = [25.0 + i for i in range(len(precips))]
    series = _series(precips, temps)
    target_idx = 7
    daily_json = {
        'time': series['date'].dt.strftime('%Y-%m-%d').tolist(),
        'temperature_2m_max': temps,
        'precipitation_sum': precips,
        'wind_speed_10m_max': [10.0] * len(precips),
        'wind_direction_10m_dominant': [180] * len(precips),
    }
    served = weather_for_target(daily_json, daily_json['time'][target_idx])
    trained = dryness_features(series).iloc[target_idx]

    for col in DRYNESS_FEATURE_COLUMNS:
        assert served[col] == pytest.approx(trained[col]), col
    assert served['days_since_rain'] == 3
    assert served['temp_max'] == temps[target_idx]


def test_missing_target_day_returns_none():
    assert weather_for_target({'time': ['2026-07-01']}, '2026-07-05') is None
