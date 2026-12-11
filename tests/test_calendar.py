import pandas as pd

from src.features import add_calendar_features


def test_is_weekend_marks_saturday_and_sunday():
    # 2026-12-11 Cuma, 12 Cumartesi, 13 Pazar, 14 Pazartesi
    panel = pd.DataFrame({'date': pd.date_range('2026-12-11', periods=4)})
    assert add_calendar_features(panel)['is_weekend'].tolist() == [0, 1, 1, 0]
