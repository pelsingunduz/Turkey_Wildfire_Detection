import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from src.models.occurrence import calibrate_model, reliability_table


def _rare_event_data(n, seed):
    """~%5 pozitif oranlı, tek özellikli sentetik veri (x büyüdükçe olasılık artar)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(2 * x - 4)))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({'x': x}), y


def test_calibration_fixes_inflated_probabilities_without_hurting_ranking():
    """scale_pos_weight ile eğitilmiş modelin skorları şişkin olmalı; kalibrasyon
    sonrası Brier düşmeli, ortalama tahmin gerçek orana yaklaşmalı, AUC korunmalı."""
    X_fit, y_fit = _rare_event_data(4000, seed=0)
    X_cal, y_cal = _rare_event_data(4000, seed=1)
    X_test, y_test = _rare_event_data(4000, seed=2)

    model = XGBClassifier(n_estimators=50, max_depth=2,
                          scale_pos_weight=(y_fit == 0).sum() / (y_fit == 1).sum(), random_state=0)
    model.fit(X_fit, y_fit)
    raw = model.predict_proba(X_test)[:, 1]
    cal = calibrate_model(model, X_cal, y_cal).predict_proba(X_test)[:, 1]

    assert raw.mean() > 3 * y_test.mean()                     # ham skor şişkin
    assert abs(cal.mean() - y_test.mean()) < 0.02             # kalibre ortalama ~ gerçek oran
    assert brier_score_loss(y_test, cal) < brier_score_loss(y_test, raw)
    assert roc_auc_score(y_test, cal) > roc_auc_score(y_test, raw) - 0.02


def test_reliability_table_bins():
    y = np.array([0] * 90 + [1] * 10)
    proba = np.linspace(0, 1, 100)
    table = reliability_table(y, proba, n_bins=10)

    assert len(table) == 10
    assert table['n'].sum() == 100
    assert table['actual_rate'].iloc[-1] == 1.0   # en yüksek kutu = son 10 örnek = hepsi pozitif
    assert table['mean_predicted'].is_monotonic_increasing
