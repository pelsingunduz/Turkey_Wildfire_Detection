import pandas as pd

from src.features import add_neighbor_features, neighbor_map


def _cells(ids):
    rows = []
    for gid in ids:
        lat, lon = (float(x) for x in gid.split('_'))
        rows.append((gid, lat, lon))
    return pd.DataFrame(rows, columns=['grid_id', 'grid_lat', 'grid_lon'])


def test_neighbor_map_finds_only_adjacent_cells():
    cells = _cells(['38.0_27.0', '38.25_27.0', '38.25_27.25', '38.75_27.0'])
    nbrs = neighbor_map(cells)

    assert sorted(nbrs['38.0_27.0']) == ['38.25_27.0', '38.25_27.25']   # çapraz komşu dahil
    assert nbrs['38.75_27.0'] == []                                     # 2 hücre uzakta: komşu değil


def test_neighbor_features_use_only_past_days():
    """Komşuda 2. gün yangın var: hedef hücrenin 2. gün feature'ı 0 (bugünü görmez),
    3. gün lag_1 = 1/8, rolling_7 = (0 + 1) / 2 gün / 8."""
    dates = pd.date_range('2026-01-01', periods=3)
    rows = []
    for gid, lat, lon in [('38.0_27.0', 38.0, 27.0), ('38.25_27.0', 38.25, 27.0)]:
        for d in dates:
            fire = int(gid == '38.25_27.0' and d == dates[1])
            rows.append({'grid_id': gid, 'grid_lat': lat, 'grid_lon': lon, 'date': d, 'fire_occurred': fire})
    out = add_neighbor_features(pd.DataFrame(rows))
    target = out[out['grid_id'] == '38.0_27.0'].set_index('date')

    assert target.loc[dates[1], 'neighbor_lag_1_rate'] == 0
    assert target.loc[dates[2], 'neighbor_lag_1_rate'] == 1 / 8
    assert target.loc[dates[2], 'neighbor_rolling_7_rate'] == (0 + 1) / 2 / 8


def test_serving_neighbor_features_match_training_panel():
    """Training/serving skew testi: as_of günü için serving'in hesapladığı değer,
    eğitim panelinde as_of + 1 günü için hesaplanan değerle aynı olmalı."""
    from src.features import neighbor_features_as_of

    dates = pd.date_range('2026-01-01', periods=10)
    cells = [('38.0_27.0', 38.0, 27.0), ('38.25_27.0', 38.25, 27.0), ('38.0_27.25', 38.0, 27.25)]
    # Gerçekte daily_summary, panelin kurulduğu hücrelerin hepsini içerir (her hücre en az
    # bir kez yanmıştır). Bu yüzden 38.0_27.0'a da pencere dışında (0. gün) bir yangın veriyoruz.
    fires = {('38.0_27.0', 0), ('38.25_27.0', 3), ('38.25_27.0', 7), ('38.0_27.25', 8), ('38.0_27.25', 9)}
    rows = [{'grid_id': g, 'grid_lat': la, 'grid_lon': lo, 'date': d,
             'fire_occurred': int((g, i) in fires), 'fire_count': int((g, i) in fires)}
            for g, la, lo in cells for i, d in enumerate(dates)]
    panel = add_neighbor_features(pd.DataFrame(rows))
    daily_summary = pd.DataFrame([r for r in rows if r['fire_count'] > 0])

    as_of = dates[8]
    served = neighbor_features_as_of(daily_summary, as_of).set_index('grid_id')
    trained = panel[panel['date'] == dates[9]].set_index('grid_id')

    for col in ['neighbor_lag_1_rate', 'neighbor_rolling_7_rate']:
        for gid, _, _ in cells:
            assert served.loc[gid, col] == trained.loc[gid, col], (gid, col)
