import pandas as pd

from src.geocode_grid import relabel_foreign_cells

TR = ["Van", "Ağrı", "Edirne"]


def _names(rows):
    return pd.DataFrame(rows, columns=["grid_id", "province", "district"])


def test_foreign_cell_gets_nearest_turkish_label():
    names = _names([
        ("39.25_43.75", "Van", "Çaldıran"),
        ("39.75_44.0", "Ağrı", "Doğubayazıt"),
        ("39.25_44.0", "Batı Azerbaycan Eyaleti", "Çaldıran Şehristanı"),
    ])
    fixed, changes = relabel_foreign_cells(names, TR)

    assert fixed.loc[2, "province"] == "Van"
    assert fixed.loc[2, "district"] == "Çaldıran"
    assert changes == [{
        "grid_id": "39.25_44.0",
        "from": "Batı Azerbaycan Eyaleti - Çaldıran Şehristanı",
        "to": "Van - Çaldıran",
    }]


def test_unknown_cell_is_relabeled_and_turkish_cells_untouched():
    names = _names([
        ("41.5_26.5", "Edirne", "Merkez"),
        ("41.5_26.25", "Bilinmiyor", "Bilinmiyor"),
    ])
    fixed, changes = relabel_foreign_cells(names, TR)

    assert fixed.loc[0].tolist() == ["41.5_26.5", "Edirne", "Merkez"]
    assert fixed.loc[1, "province"] == "Edirne"
    assert len(changes) == 1
    assert names.loc[1, "province"] == "Bilinmiyor"  # girdi değişmedi


def test_all_turkish_means_no_changes():
    names = _names([("39.25_43.75", "Van", "Çaldıran")])
    fixed, changes = relabel_foreign_cells(names, TR)
    assert changes == []
    assert fixed.equals(names)
