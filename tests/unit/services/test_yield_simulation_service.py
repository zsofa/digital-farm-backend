from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock, Mock

import pytest

from services import yield_simulation_service as service


SEASON_ID = 57
PARCEL_ID = 34
SIMULATION_ID = 81
CREATED_AT = datetime(2026, 9, 2, 9, 0, tzinfo=timezone.utc)


@pytest.fixture
def database(monkeypatch):
    connections = []
    monkeypatch.setattr(service, "get_connection", lambda: connections.pop(0))

    def queue_connection(*, row=None, rows=()):
        connection = MagicMock()
        connection.__enter__.return_value = connection
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = row
        cursor.fetchall.return_value = list(rows)
        connections.append(connection)
        return connection, cursor

    return queue_connection


@pytest.fixture
def model_result():
    return {
        "season": {"id": SEASON_ID},
        "parcel": {"county_name": "Pest"},
        "soil": {
            "source": "user",
            "soil_ph": 6.8,
            "soil_soc_g_kg": 18.5,
            "soil_clay_pct": 24.0,
        },
        "yield_simulation": {
            "recent_yield_mean_t_ha": 5.4,
            "model_type": "xgboost",
            "model_version": "xgb-v2",
            "recent_yield_years": [2023, 2024, 2025],
            "scenarios": {
                "dry_hot": {
                    "temperature_c": 14,
                    "precipitation_mm": 280,
                    "predicted_yield_t_ha": 4.8,
                    "estimated_total_t": 24,
                },
                "expected": {
                    "temperature_c": 12,
                    "precipitation_mm": 350,
                    "predicted_yield_t_ha": 5.6,
                    "estimated_total_t": 28,
                },
                "wet_cool": {
                    "temperature_c": 10,
                    "precipitation_mm": 420,
                    "predicted_yield_t_ha": 5.9,
                    "estimated_total_t": 29.5,
                },
            },
        },
    }


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (None, "Parcel season not found: 57"),
        ((PARCEL_ID, 3, False), "Yield simulations cannot be created for an inactive parcel."),
    ],
    ids=["missing-season", "inactive-parcel"],
)
def test_creation_stops_before_prediction_when_the_season_is_unavailable(
    database, monkeypatch, row, message
):
    _, cursor = database(row=row)
    predict = Mock()
    monkeypatch.setattr(service, "simulate_parcel_season", predict)

    with pytest.raises(ValueError) as error:
        service.create_yield_simulation(SEASON_ID)

    assert str(error.value) == message
    assert cursor.execute.call_args.args[1] == (SEASON_ID,)
    predict.assert_not_called()


def test_creation_saves_the_input_snapshot_and_all_scenarios_under_the_new_id(
    database, monkeypatch, model_result
):
    database(row=(PARCEL_ID, 3, True))
    connection, cursor = database(row=(SIMULATION_ID,))
    predict = Mock(return_value=model_result)
    monkeypatch.setattr(service, "simulate_parcel_season", predict)

    result = service.create_yield_simulation(SEASON_ID)

    predict.assert_called_once_with(SEASON_ID)
    assert result == {"simulation_id": SIMULATION_ID}

    header, *scenarios = cursor.execute.call_args_list
    assert header.args[1] == (
        SEASON_ID, "Pest", "user", 6.8, 18.5, 24.0, 5.4,
        "xgboost", 3, "xgb-v2", [2023, 2024, 2025],
    )
    assert sorted(call.args[1] for call in scenarios) == [
        (SIMULATION_ID, "dry_hot", 14, 280, 4.8, 24),
        (SIMULATION_ID, "expected", 12, 350, 5.6, 28),
        (SIMULATION_ID, "wet_cool", 10, 420, 5.9, 29.5),
    ]
    connection.__exit__.assert_called_once_with(None, None, None)


def test_scenario_write_failure_propagates_out_of_the_header_transaction(
    database, monkeypatch, model_result
):
    database(row=(PARCEL_ID, 3, True))
    connection, cursor = database(row=(SIMULATION_ID,))
    monkeypatch.setattr(service, "simulate_parcel_season", Mock(return_value=model_result))
    failure = RuntimeError("Scenario insert failed")
    cursor.execute.side_effect = [None, None, failure]

    with pytest.raises(RuntimeError, match="Scenario insert failed"):
        service.create_yield_simulation(SEASON_ID)

    assert cursor.execute.call_count == 3
    exception_type, exception, _ = connection.__exit__.call_args.args
    assert exception_type is RuntimeError
    assert exception is failure


def test_missing_simulation_skips_the_scenario_query(database):
    _, cursor = database(row=None)

    with pytest.raises(ValueError, match=r"^Yield simulation not found: 81$"):
        service.get_simulation(SIMULATION_ID)

    cursor.execute.assert_called_once()
    assert cursor.execute.call_args.args[1] == (SIMULATION_ID,)


def test_details_preserve_historical_inputs_and_match_weather_data_by_scenario_name(database):
    header = (
        SIMULATION_ID, SEASON_ID, "Pest", "user",
        Decimal("6.8"), Decimal("18.5"), Decimal("24"), Decimal("5.4"),
        "xgboost", CREATED_AT, 2, 3, 2026, "wheat",
        PARCEL_ID, "North Field", Decimal("5"), "outdated",
        "xgb-v2", [2023, 2024, 2025], 2,
    )
    _, cursor = database(
        row=header,
        rows=[
            ("wet_cool", 10, 420, Decimal("5.9"), Decimal("29.5")),
            ("dry_hot", 14, 280, Decimal("4.8"), Decimal("24")),
            ("expected", 12, 350, Decimal("5.6"), Decimal("28")),
        ],
    )

    result = service.get_simulation(SIMULATION_ID)

    assert [call.args[1] for call in cursor.execute.call_args_list] == [
        (SIMULATION_ID,), (SIMULATION_ID,),
    ]
    assert result == {
        "simulation_id": SIMULATION_ID,
        "simulation_number": 2,
        "parcel_season_id": SEASON_ID,
        "county_name": "Pest",
        "soil": {
            "source": "user",
            "soil_ph": 6.8,
            "soil_soc_g_kg": 18.5,
            "soil_clay_pct": 24.0,
        },
        "recent_yield_mean_t_ha": 5.4,
        "model_type": "xgboost",
        "model_version": "xgb-v2",
        "recent_yield_years": [2023, 2024, 2025],
        "created_at": CREATED_AT.isoformat(),
        "parcel_revision_at_run": 2,
        "current_parcel_revision": 3,
        "status": "outdated",
        "season": {"season_start_year": 2026, "crop": "wheat"},
        "parcel": {"id": PARCEL_ID, "name": "North Field", "official_area_ha": 5.0},
        "scenarios": {
            "dry_hot": {
                "temperature_c": 14.0, "precipitation_mm": 280.0,
                "predicted_yield_t_ha": 4.8, "estimated_total_t": 24.0,
            },
            "expected": {
                "temperature_c": 12.0, "precipitation_mm": 350.0,
                "predicted_yield_t_ha": 5.6, "estimated_total_t": 28.0,
            },
            "wet_cool": {
                "temperature_c": 10.0, "precipitation_mm": 420.0,
                "predicted_yield_t_ha": 5.9, "estimated_total_t": 29.5,
            },
        },
    }


@pytest.mark.parametrize(
    ("yield_value", "total", "status", "revision", "version", "years"),
    [
        (Decimal("5.6"), Decimal("28"), "current", 3, "xgb-v2", [2023, 2024, 2025]),
        (Decimal("0"), Decimal("0"), "current", 3, "xgb-v2", [2023, 2024, 2025]),
        (None, None, "outdated", 2, None, None),
    ],
    ids=["recorded-estimate", "zero-estimate", "legacy-run-without-estimate"],
)
def test_history_distinguishes_zero_estimates_from_missing_historical_data(
    database, yield_value, total, status, revision, version, years
):
    _, cursor = database(rows=[(
        SIMULATION_ID, CREATED_AT, Decimal("5.4"), "xgboost", revision, 3,
        yield_value, total, status, version, years, 2,
    )])

    result = service.list_simulations_for_parcel_season(SEASON_ID)

    assert cursor.execute.call_args.args[1] == (SEASON_ID,)
    assert result == [{
        "simulation_id": SIMULATION_ID,
        "simulation_number": 2,
        "created_at": CREATED_AT.isoformat(),
        "recent_yield_mean_t_ha": 5.4,
        "model_type": "xgboost",
        "model_version": version,
        "recent_yield_years": years,
        "parcel_revision_at_run": revision,
        "current_parcel_revision": 3,
        "expected_yield_t_ha": None if yield_value is None else float(yield_value),
        "expected_total_t": None if total is None else float(total),
        "status": status,
    }]


def test_history_is_empty_for_a_season_without_simulations(database):
    database(rows=[])

    assert service.list_simulations_for_parcel_season(SEASON_ID) == []