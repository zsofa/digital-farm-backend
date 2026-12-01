from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from ml.scenarios import weather_scenarios as weather


@pytest.mark.parametrize(
    ("crop", "today", "expected_year"),
    [
        ("wheat", date(2025, 8, 31), 2025),
        ("wheat", date(2025, 9, 1), 2026),
        ("barley", date(2025, 8, 31), 2025),
        ("barley", date(2025, 9, 1), 2026),
        ("maize", date(2024, 2, 29), 2024),
        ("maize", date(2024, 3, 1), 2025),
        ("maize", date(2024, 12, 31), 2025),
    ],
)
def test_next_season_start_year(crop, today, expected_year):
    assert weather.get_next_season_start_year(crop, today) == expected_year


def test_next_season_rejects_unsupported_crop():
    with pytest.raises(ValueError, match="Unsupported crop: rice"):
        weather.get_next_season_start_year("rice", date(2025, 1, 1))


@pytest.fixture
def database(monkeypatch):
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(weather, "get_connection", lambda: connection)
    return connection, cursor


def test_load_weather_history_filters_orders_and_converts_rows(database):
    connection, cursor = database
    cursor.fetchall.return_value = [
        (2022, Decimal("10.25"), Decimal("415.5")),
        (2023, Decimal("11.75"), Decimal("380.0")),
    ]

    history = weather.load_weather_history("Vas", "maize", 2024)

    cursor.execute.assert_called_once()
    query, parameters = cursor.execute.call_args.args
    query = " ".join(query.lower().split())
    assert "county_name = %s" in query
    assert "crop = %s" in query
    assert "season_start_year < %s" in query
    assert "order by season_start_year" in query
    assert parameters == ("Vas", "maize", 2024)
    assert history == [
        {"year": 2022, "temperature": 10.25, "precipitation": 415.5},
        {"year": 2023, "temperature": 11.75, "precipitation": 380.0},
    ]
    assert all(isinstance(row["temperature"], float) for row in history)
    assert all(isinstance(row["precipitation"], float) for row in history)
    connection.close.assert_called_once_with()


def test_load_weather_history_reports_missing_data(database):
    connection, cursor = database
    cursor.fetchall.return_value = []

    with pytest.raises(ValueError, match="No historical weather found for Vas, wheat"):
        weather.load_weather_history("Vas", "wheat", 2025)

    connection.close.assert_called_once_with()


def test_load_weather_history_closes_connection_on_query_failure(database):
    connection, cursor = database
    cursor.execute.side_effect = RuntimeError("Query failed")

    with pytest.raises(RuntimeError, match="Query failed"):
        weather.load_weather_history("Vas", "barley", 2025)

    connection.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("calculate", "args", "seasons", "message"),
    [
        (weather.calculate_temperature_scenarios, (2025,), 14, "15 temperature seasons"),
        (weather.calculate_precipitation_scenarios, (), 9, "10 precipitation seasons"),
    ],
)
def test_scenarios_require_sufficient_history(calculate, args, seasons, message):
    history = [
        {"year": 2010 + index, "temperature": 12.0, "precipitation": 300.0}
        for index in range(seasons)
    ]

    with pytest.raises(ValueError, match=message):
        calculate(history, *args)


def test_weather_scenarios_combine_recent_temperature_and_precipitation(monkeypatch):
    residuals = [-1, -1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1]
    history = [{"year": 2009, "temperature": 80.0, "precipitation": 9000.0}]
    history.extend(
        {
            "year": 2010 + index,
            "temperature": 10.12345 + 0.5 * index + residual,
            "precipitation": 100.1234 + 10 * index,
        }
        for index, residual in enumerate(residuals)
    )
    load_history = MagicMock(return_value=history)
    monkeypatch.setattr(weather, "load_weather_history", load_history)

    scenarios = weather.create_weather_scenarios("Vas", "barley", 2025)

    load_history.assert_called_once_with("Vas", "barley", 2025)
    assert scenarios == {
        "dry_hot": {"temperature_c": 18.623, "precipitation_mm": 168.12},
        "expected": {"temperature_c": 17.623, "precipitation_mm": 195.12},
        "wet_cool": {"temperature_c": 16.623, "precipitation_mm": 222.12},
    }