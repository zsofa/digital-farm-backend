from decimal import Decimal
from unittest.mock import MagicMock, Mock

import pytest

from services import parcel_simulation_service as service


SEASON_ID = 57
PARCEL_ID = 34


@pytest.fixture
def database(monkeypatch):
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(service, "get_connection", lambda: connection)
    return connection, cursor


@pytest.fixture
def dependencies(monkeypatch):
    dependencies = Mock()
    monkeypatch.setattr(service, "resolve_parcel_county", dependencies.county)
    monkeypatch.setattr(service, "resolve_parcel_soil", dependencies.soil)
    monkeypatch.setattr(service, "simulate_yield_scenarios", dependencies.predict)
    return dependencies


def season_row(fertilizer_type="CAN", quantity=Decimal("120.5")):
    return (
        SEASON_ID, PARCEL_ID, "North Field", Decimal("4.25"),
        "Winter wheat baseline", 2027, "wheat", "reduced",
        False, "low", fertilizer_type, quantity,
    )


@pytest.mark.parametrize(
    ("fertilizer_type", "stored_quantity", "expected_quantity"),
    [
        (None, None, None),
        ("CAN", Decimal("0"), 0.0),
        ("urea", Decimal("120.5"), 120.5),
    ],
    ids=["no-fertilizer", "zero-quantity", "fractional-quantity"],
)
def test_load_preserves_the_difference_between_missing_and_zero_fertilizer(
    database, fertilizer_type, stored_quantity, expected_quantity
):
    connection, cursor = database
    cursor.fetchone.return_value = season_row(fertilizer_type, stored_quantity)

    result = service.load_parcel_season(SEASON_ID)

    assert cursor.execute.call_args.args[1] == (SEASON_ID,)
    assert result["parcel_season_id"] == SEASON_ID
    assert result["parcel_id"] == PARCEL_ID
    assert result["official_area_ha"] == 4.25
    assert isinstance(result["official_area_ha"], float)
    assert result["fertilizer_type"] == fertilizer_type
    assert result["fertilizer_quantity_kg_ha"] == expected_quantity
    if expected_quantity is not None:
        assert isinstance(result["fertilizer_quantity_kg_ha"], float)
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("soil_source", ["user", "soilgrids"])
def test_simulation_passes_model_inputs_and_preserves_plan_and_soil_metadata(
    database, dependencies, soil_source
):
    _, cursor = database
    cursor.fetchone.return_value = season_row()
    soil_values = {
        "soil_ph": 6.8,
        "soil_soc_g_kg": 19.5,
        "soil_clay_pct": 24.0,
    }
    dependencies.county.return_value = "Pest"
    dependencies.soil.return_value = {
        **soil_values,
        "source": soil_source,
        "measured_at": "2026-04-01" if soil_source == "user" else None,
    }
    prediction = {
        "model_type": "xgboost",
        "model_version": "xgb-v2",
        "recent_yield_mean_t_ha": 5.4,
        "recent_yield_years": [2023, 2024, 2025],
        "scenarios": {
            "dry_hot": {"predicted_yield_t_ha": 4.8, "estimated_total_t": 20.4},
            "expected": {"predicted_yield_t_ha": 5.6, "estimated_total_t": 23.8},
            "wet_cool": {"predicted_yield_t_ha": 6.0, "estimated_total_t": 25.5},
        },
    }
    dependencies.predict.return_value = prediction

    result = service.simulate_parcel_season(SEASON_ID)

    dependencies.county.assert_called_once_with(PARCEL_ID)
    dependencies.soil.assert_called_once_with(PARCEL_ID)
    dependencies.predict.assert_called_once_with(
        county_name="Pest",
        crop="wheat",
        target_season_start_year=2027,
        soil=soil_values,
        area_ha=4.25,
    )
    assert result == {
        "parcel": {
            "id": PARCEL_ID,
            "name": "North Field",
            "official_area_ha": 4.25,
            "county_name": "Pest",
        },
        "season": {
            "id": SEASON_ID,
            "plan_name": "Winter wheat baseline",
            "season_start_year": 2027,
            "crop": "wheat",
            "farming_strategy": "reduced",
            "is_irrigated": False,
            "machine_use": "low",
            "fertilizer_type": "CAN",
            "fertilizer_quantity_kg_ha": 120.5,
        },
        "soil": {"source": soil_source, **soil_values},
        "yield_simulation": prediction,
    }


def test_missing_season_stops_before_parcel_lookups_or_prediction(database, dependencies):
    connection, cursor = database
    cursor.fetchone.return_value = None

    with pytest.raises(ValueError, match=r"^Parcel season not found: 57$"):
        service.simulate_parcel_season(SEASON_ID)

    connection.close.assert_called_once_with()
    dependencies.county.assert_not_called()
    dependencies.soil.assert_not_called()
    dependencies.predict.assert_not_called()


def test_database_error_closes_the_connection_and_stops_the_simulation(database, dependencies):
    connection, cursor = database
    cursor.execute.side_effect = RuntimeError("Database unavailable")

    with pytest.raises(RuntimeError, match="Database unavailable"):
        service.simulate_parcel_season(SEASON_ID)

    connection.close.assert_called_once_with()
    dependencies.predict.assert_not_called()


@pytest.mark.parametrize("lookup", ["county", "soil"])
def test_failed_parcel_lookup_preserves_the_error_and_skips_prediction(
    database, dependencies, lookup
):
    _, cursor = database
    cursor.fetchone.return_value = season_row()
    dependencies.county.return_value = "Pest"
    error = ValueError(f"Unavailable {lookup} data")
    getattr(dependencies, lookup).side_effect = error

    with pytest.raises(ValueError) as raised:
        service.simulate_parcel_season(SEASON_ID)

    assert raised.value is error
    dependencies.predict.assert_not_called()