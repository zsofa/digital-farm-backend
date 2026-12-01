import sqlite3
from contextlib import contextmanager

import pytest

from ml.scenarios import weather_scenarios as weather


class SQLiteWeatherConnection:
    def __init__(self, database_path):
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute("ATTACH DATABASE ? AS processed", (str(database_path),))

    @contextmanager
    def cursor(self):
        cursor = self.connection.cursor()
        try:
            yield SQLiteWeatherCursor(cursor)
        finally:
            cursor.close()

    def close(self):
        self.connection.close()


class SQLiteWeatherCursor:
    def __init__(self, cursor):
        self.cursor = cursor

    def execute(self, query, parameters):
        return self.cursor.execute(query.replace("%s", "?"), parameters)

    def fetchall(self):
        return self.cursor.fetchall()


@pytest.fixture
def weather_database(tmp_path, monkeypatch):
    database_path = tmp_path / "weather.sqlite"
    connection = sqlite3.connect(database_path)
    connection.execute(
        """
        CREATE TABLE weather_seasonal (
            county_name TEXT NOT NULL,
            crop TEXT NOT NULL,
            season_start_year INTEGER NOT NULL,
            season_mean_temperature_c REAL NOT NULL,
            season_precipitation_mm REAL NOT NULL
        )
        """
    )
    monkeypatch.setattr(
        weather,
        "get_connection",
        lambda: SQLiteWeatherConnection(database_path),
    )
    try:
        yield connection
    finally:
        connection.close()


def test_scenarios_use_only_prior_seasons_for_the_requested_county_and_crop(
    weather_database,
):
    rows = [
        ("Vas", "maize", 2010 + index, 10 + 0.5 * index, 100 + 10 * index)
        for index in reversed(range(15))
    ]
    rows.extend(
        [
            ("Vas", "maize", 2009, 90, 9000),
            ("Vas", "maize", 2025, 80, 8000),
            ("Vas", "maize", 2026, 70, 7000),
            ("Zala", "maize", 2024, 60, 6000),
            ("Vas", "wheat", 2024, 50, 5000),
        ]
    )
    weather_database.executemany(
        "INSERT INTO weather_seasonal VALUES (?, ?, ?, ?, ?)", rows
    )
    weather_database.commit()

    history = weather.load_weather_history("Vas", "maize", 2025)
    assert [row["year"] for row in history] == list(range(2009, 2025))

    scenarios = weather.create_weather_scenarios("Vas", "maize", 2025)

    assert scenarios == {
        "dry_hot": {"temperature_c": 17.5, "precipitation_mm": 168.0},
        "expected": {"temperature_c": 17.5, "precipitation_mm": 195.0},
        "wet_cool": {"temperature_c": 17.5, "precipitation_mm": 222.0},
    }


def test_target_season_alone_does_not_count_as_historical_weather(weather_database):
    weather_database.execute(
        "INSERT INTO weather_seasonal VALUES (?, ?, ?, ?, ?)",
        ("Vas", "barley", 2025, 12.5, 420),
    )
    weather_database.commit()

    with pytest.raises(ValueError, match=r"No historical weather found for Vas, barley"):
        weather.create_weather_scenarios("Vas", "barley", 2025)