import sqlite3
from contextlib import closing, contextmanager
from types import SimpleNamespace

import pandas as pd
import pytest

from ml.training import dataset


class TrainingCursor(sqlite3.Cursor):
    @property
    def description(self):
        return [SimpleNamespace(name=column[0]) for column in super().description]


class TrainingConnection(sqlite3.Connection):
    @contextmanager
    def cursor(self):
        with closing(super().cursor(factory=TrainingCursor)) as cursor:
            yield cursor


@pytest.fixture
def database(monkeypatch):
    with closing(sqlite3.connect(":memory:", factory=TrainingConnection)) as connection:
        connection.executescript(
            """
            ATTACH DATABASE ':memory:' AS ml;
            ATTACH DATABASE ':memory:' AS processed;

            CREATE TABLE ml.training_dataset (
                yield_year INTEGER,
                season_start_year INTEGER,
                county_name TEXT,
                crop TEXT,
                soil_ph REAL,
                soil_soc_g_kg REAL,
                soil_clay_pct REAL,
                recent_yield_mean_t_ha REAL,
                average_yield_t_ha REAL
            );

            CREATE TABLE processed.weather_seasonal (
                season_start_year INTEGER,
                county_name TEXT,
                crop TEXT,
                season_mean_temperature_c REAL,
                season_precipitation_mm REAL
            );
            """
        )
        monkeypatch.setattr(dataset, "get_connection", lambda: connection)
        yield connection


def test_load_dataset_joins_matching_weather_and_orders_training_rows(database):
    database.executemany(
        "INSERT INTO ml.training_dataset VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (2025, 2024, "Zala", "wheat", 7.1, 21.0, 30.0, 6.0, 6.5),
            (2025, 2024, "Vas", "wheat", 6.4, 18.0, 24.0, 5.0, 5.5),
            (2025, 2024, "Vas", "barley", 6.4, 18.0, 24.0, 4.0, 4.5),
            (2024, 2023, "Zala", "wheat", 7.1, 21.0, 30.0, 5.8, 6.2),
            (2025, 2025, "Vas", "maize", 6.4, 18.0, 24.0, 7.0, 7.5),
        ],
    )
    database.executemany(
        "INSERT INTO processed.weather_seasonal VALUES (?, ?, ?, ?, ?)",
        [
            (2024, "Vas", "wheat", 11.5, 410.0),
            (2023, "Zala", "wheat", 10.0, 390.0),
            (2024, "Vas", "barley", 12.0, 420.0),
            (2024, "Zala", "wheat", 13.0, 430.0),
            (2024, "Vas", "maize", 17.0, 310.0),
        ],
    )

    result = dataset.load_dataset()

    expected = pd.DataFrame(
        [
            (2024, "Zala", "wheat", 7.1, 21.0, 30.0, 10.0, 390.0, 5.8, 6.2),
            (2025, "Vas", "barley", 6.4, 18.0, 24.0, 12.0, 420.0, 4.0, 4.5),
            (2025, "Vas", "wheat", 6.4, 18.0, 24.0, 11.5, 410.0, 5.0, 5.5),
            (2025, "Zala", "wheat", 7.1, 21.0, 30.0, 13.0, 430.0, 6.0, 6.5),
        ],
        columns=[
            "yield_year",
            "county_name",
            "crop",
            "soil_ph",
            "soil_soc_g_kg",
            "soil_clay_pct",
            "season_temperature_c",
            "season_precipitation_mm",
            "recent_yield_mean_t_ha",
            "average_yield_t_ha",
        ],
    )
    pd.testing.assert_frame_equal(result, expected)