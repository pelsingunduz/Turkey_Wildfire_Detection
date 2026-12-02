import pandas as pd

from src.models.anomaly import calculate_zscore_features, flag_anomalies


def _one_grid(counts):
    """Tek hücrelik, ardışık günlerden oluşan küçük bir test tablosu."""
    return pd.DataFrame({
        'grid_id': 'g',
        'date': pd.date_range('2026-01-01', periods=len(counts)),
        'fire_count': counts,
    })


def test_spike_after_constant_history_is_anomaly():
    """1,1,1 -> 16: std=0 olsa da belirgin sıçrama anomali sayılmalı (Fethiye örneği)."""
    last = flag_anomalies(calculate_zscore_features(_one_grid([1, 1, 1, 16]))).iloc[-1]
    assert last['z_score'] == 15
    assert last['is_anomaly']


def test_tiny_std_does_not_inflate_z_score():
    """1,1,2 -> 4: std=0.58 ile bölünce z yapay olarak 4.6 çıkıyordu; artık anomali değil."""
    last = flag_anomalies(calculate_zscore_features(_one_grid([1, 1, 2, 4]))).iloc[-1]
    assert not last['is_anomaly']


def test_single_previous_observation_gives_no_z_score():
    """Tek geçmiş gözlemden sapma hesaplanamaz -- hâlâ 'yetersiz veri' (NaN)."""
    assert pd.isna(calculate_zscore_features(_one_grid([1, 16])).iloc[-1]['z_score'])