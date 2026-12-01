from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from ml.training import dataset


COLUMNS = [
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
]

NUMERIC_COLUMNS = COLUMNS[3:]


@pytest.fixture
def database(monkeypatch):
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.description = [SimpleNamespace(name=name) for name in COLUMNS]
    monkeypatch.setattr(dataset, "get_connection", lambda: connection)
    return connection, cursor


def test_load_dataset_converts_database_values_to_numeric_columns(database):
    connection, cursor = database
    cursor.fetchall.return_value = [
        (
            2024, "Vas", "wheat",
            Decimal("6.4"), "18.5", Decimal("24.2"),
            "11.75", Decimal("438.25"), "5.125", Decimal("5.75"),
        ),
        (
            2025, "Zala", "maize",
            "7.1", Decimal("21.25"), "30.5",
            Decimal("16.5"), "382.5", Decimal("6.25"), "6.875",
        ),
    ]

    result = dataset.load_dataset()

    expected = pd.DataFrame(
        [
            [2024, "Vas", "wheat", 6.4, 18.5, 24.2, 11.75, 438.25, 5.125, 5.75],
            [2025, "Zala", "maize", 7.1, 21.25, 30.5, 16.5, 382.5, 6.25, 6.875],
        ],
        columns=COLUMNS,
    )
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
    assert all(pd.api.types.is_numeric_dtype(result[name]) for name in NUMERIC_COLUMNS)
    connection.close.assert_called_once_with()


def test_load_dataset_preserves_columns_when_query_returns_no_rows(database):
    connection, cursor = database
    cursor.fetchall.return_value = []

    result = dataset.load_dataset()

    assert result.empty
    assert result.columns.tolist() == COLUMNS
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("operation", ["execute", "fetchall"])
def test_load_dataset_closes_connection_on_database_failure(database, operation):
    connection, cursor = database
    getattr(cursor, operation).side_effect = RuntimeError("Database unavailable")

    with pytest.raises(RuntimeError, match="Database unavailable"):
        dataset.load_dataset()

    connection.close.assert_called_once_with()