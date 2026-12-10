import json

from src.daily_summary import build_summary, write_summary


def _region(province, district, prob, weather=True):
    return {
        "grid_id": "x",
        "display_name": f"{province} - {district}",
        "province": province,
        "district": district,
        "grid_lat": 0.0,
        "grid_lon": 0.0,
        "target_date": "2026-12-10",
        "fire_probability": prob,
        "weather_used": weather,
    }


def test_build_summary_ranks_and_percentages():
    regions = [_region("Muğla", "Marmaris", 0.2654), _region("Antalya", "Serik", 0.12)]
    summary = build_summary(regions, "2026-12-09T15:00+03:00")

    assert summary["generated_at"] == "2026-12-09T15:00+03:00"
    assert summary["target_date"] == "2026-12-10"
    assert summary["weather_used"] is True
    assert [r["rank"] for r in summary["regions"]] == [1, 2]
    assert summary["regions"][0]["probability_pct"] == 26.5
    assert summary["regions"][0]["display_name"] == "Muğla - Marmaris"


def test_build_summary_weather_flag_false_when_any_region_lacks_weather():
    regions = [_region("Muğla", "Marmaris", 0.2), _region("Antalya", "Serik", 0.1, weather=False)]
    assert build_summary(regions, "t")["weather_used"] is False


def test_build_summary_empty_regions():
    summary = build_summary([], "t")
    assert summary["regions"] == []
    assert summary["target_date"] is None
    assert summary["weather_used"] is False


def test_write_summary_keeps_turkish_characters(tmp_path):
    path = tmp_path / "out" / "daily_summary.json"
    write_summary(build_summary([_region("Muğla", "Köyceğiz", 0.1)], "t"), str(path))

    raw = path.read_text(encoding="utf-8")
    assert "Köyceğiz" in raw
    assert json.loads(raw)["regions"][0]["district"] == "Köyceğiz"


def test_unique_by_name_keeps_highest_and_limits():
    from src.daily_summary import unique_by_name

    regions = [
        _region("Van", "Çaldıran", 0.14),
        _region("Ağrı", "Doğubayazıt", 0.13),
        _region("Van", "Çaldıran", 0.12),
        _region("Bitlis", "Adilcevaz", 0.11),
    ]
    unique = unique_by_name(regions, 2)

    assert [r["display_name"] for r in unique] == ["Van - Çaldıran", "Ağrı - Doğubayazıt"]
    assert unique[0]["fire_probability"] == 0.14
