from unittest.mock import Mock

import pytest

from services import sustainability_service as service


USER_ID = 7
SEASON_ID = 57
PARCEL_ID = 34

SEASON = {
    "parcel_season_id": SEASON_ID,
    "parcel_id": PARCEL_ID,
    "parcel_name": "North Field",
    "official_area_ha": 4.25,
    "plan_name": "Winter wheat baseline",
    "season_start_year": 2027,
    "crop": "wheat",
    "farming_strategy": "reduced",
    "machine_use": "low",
    "fertilizer_type": "CAN",
    "fertilizer_quantity_kg_ha": 120.0,
}

SOIL = {
    "source": "user",
    "soil_ph": 6.8,
    "soil_soc_g_kg": 19.5,
    "soil_clay_pct": 24.0,
}

SOIL_FIELDS = ["soil_ph", "soil_soc_g_kg", "soil_clay_pct"]


@pytest.fixture
def dependencies(monkeypatch):
    deps = Mock()
    deps.load_season.return_value = SEASON.copy()
    deps.county.return_value = "Pest"
    deps.soil.return_value = SOIL.copy()
    deps.history.return_value = []
    deps.regional_yield.return_value = (5.4, [2022, 2024, 2025])
    deps.calculate.return_value = {"sustainability_score": 0.81, "sustainability_score_100": 81}

    monkeypatch.setattr(service, "ensure_parcel_season_owned_by_user", deps.check_owner)
    monkeypatch.setattr(service, "load_parcel_season", deps.load_season)
    monkeypatch.setattr(service, "resolve_parcel_county", deps.county)
    monkeypatch.setattr(service, "resolve_parcel_soil", deps.soil)
    monkeypatch.setattr(service, "list_simulations_for_parcel_season", deps.history)
    monkeypatch.setattr(service, "calculate_recent_yield", deps.regional_yield)
    monkeypatch.setattr(service, "calculate_sustainability", deps.calculate)
    return deps


@pytest.mark.parametrize("expected_yield", [0.0, 5.8], ids=["zero-yield", "positive-yield"])
def test_uses_the_latest_current_simulation_with_a_recorded_yield(dependencies, expected_yield):
    dependencies.history.return_value = [
        {"simulation_id": 84, "status": "outdated", "expected_yield_t_ha": 7.1},
        {"simulation_id": 83, "status": "current", "expected_yield_t_ha": None},
        {"simulation_id": 82, "status": "current", "expected_yield_t_ha": expected_yield},
        {"simulation_id": 81, "status": "current", "expected_yield_t_ha": 4.9},
    ]

    result = service.calculate_parcel_season_sustainability(SEASON_ID, USER_ID)

    dependencies.check_owner.assert_called_once_with(SEASON_ID, USER_ID)
    dependencies.load_season.assert_called_once_with(SEASON_ID)
    dependencies.county.assert_called_once_with(PARCEL_ID)
    dependencies.soil.assert_called_once_with(PARCEL_ID)
    dependencies.history.assert_called_once_with(SEASON_ID)
    dependencies.regional_yield.assert_not_called()
    dependencies.calculate.assert_called_once_with(
        crop="wheat",
        farming_strategy="reduced",
        machine_use="low",
        fertilizer_type="CAN",
        fertilizer_quantity_kg_ha=120.0,
        soil_ph=6.8,
        soil_soc_g_kg=19.5,
        soil_clay_pct=24.0,
        expected_yield_t_ha=expected_yield,
        yield_source="current_simulation",
    )

    assert result == {
        "calculation_status": "complete",
        "parcel_season_id": SEASON_ID,
        "parcel": {
            "id": PARCEL_ID,
            "name": "North Field",
            "official_area_ha": 4.25,
            "county_name": "Pest",
        },
        "season": {
            "plan_name": "Winter wheat baseline",
            "season_start_year": 2027,
            "crop": "wheat",
            "farming_strategy": "reduced",
            "machine_use": "low",
            "fertilizer_type": "CAN",
            "fertilizer_quantity_kg_ha": 120.0,
        },
        "soil": SOIL,
        "yield": {
            "source": "current_simulation",
            "expected_yield_t_ha": expected_yield,
            "simulation_id": 82,
            "recent_yield_years": None,
        },
        "sustainability": dependencies.calculate.return_value,
    }


@pytest.mark.parametrize(
    "history",
    [
        [],
        [{"simulation_id": 81, "status": "outdated", "expected_yield_t_ha": 6.1}],
        [{"simulation_id": 82, "status": "current", "expected_yield_t_ha": None}],
    ],
    ids=["no-history", "outdated-estimate", "missing-estimate"],
)
def test_falls_back_to_regional_yield_and_preserves_the_source_years(dependencies, history):
    dependencies.history.return_value = history

    result = service.calculate_parcel_season_sustainability(SEASON_ID, USER_ID)

    dependencies.regional_yield.assert_called_once_with(
        county_name="Pest",
        crop="wheat",
        target_season_start_year=2027,
    )
    assert result["yield"] == {
        "source": "regional_recent_yield",
        "expected_yield_t_ha": 5.4,
        "simulation_id": None,
        "recent_yield_years": [2022, 2024, 2025],
    }
    assert dependencies.calculate.call_args.kwargs["expected_yield_t_ha"] == 5.4
    assert dependencies.calculate.call_args.kwargs["yield_source"] == "regional_recent_yield"


def test_reports_missing_management_and_soil_fields_before_looking_up_yield(dependencies):
    dependencies.load_season.return_value.update(farming_strategy="", machine_use=None)
    dependencies.soil.return_value.update(soil_ph=None, soil_soc_g_kg=0.0)
    del dependencies.soil.return_value["soil_clay_pct"]

    result = service.calculate_parcel_season_sustainability(SEASON_ID, USER_ID)

    assert result == {
        "calculation_status": "incomplete",
        "parcel_season_id": SEASON_ID,
        "parcel_id": PARCEL_ID,
        "plan_name": "Winter wheat baseline",
        "season_start_year": 2027,
        "crop": "wheat",
        "missing_inputs": ["farming_strategy", "machine_use", "soil_ph", "soil_clay_pct"],
        "sustainability": None,
    }
    dependencies.history.assert_not_called()
    dependencies.regional_yield.assert_not_called()
    dependencies.calculate.assert_not_called()


@pytest.mark.parametrize(
    "soil_outcome",
    [
        pytest.param(ValueError("Soil data unavailable"), id="lookup-error"),
        pytest.param(
            None,
            id="no-soil-record",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AttributeError,
                reason="The soil resolver can return None, but get_missing_inputs calls soil.get().",
            ),
        ),
    ],
)
def test_unavailable_soil_returns_an_incomplete_result(dependencies, soil_outcome):
    if isinstance(soil_outcome, ValueError):
        dependencies.soil.side_effect = soil_outcome
    else:
        dependencies.soil.return_value = None

    result = service.calculate_parcel_season_sustainability(SEASON_ID, USER_ID)

    assert result["calculation_status"] == "incomplete"
    assert result["missing_inputs"] == SOIL_FIELDS
    assert result["sustainability"] is None
    dependencies.history.assert_not_called()
    dependencies.calculate.assert_not_called()


def test_failed_ownership_check_stops_all_data_access(dependencies):
    dependencies.check_owner.side_effect = ValueError("Parcel season not found: 57")

    with pytest.raises(ValueError, match=r"^Parcel season not found: 57$"):
        service.calculate_parcel_season_sustainability(SEASON_ID, USER_ID)

    dependencies.check_owner.assert_called_once_with(SEASON_ID, USER_ID)
    dependencies.load_season.assert_not_called()
    dependencies.county.assert_not_called()
    dependencies.soil.assert_not_called()
    dependencies.history.assert_not_called()
    dependencies.regional_yield.assert_not_called()
    dependencies.calculate.assert_not_called()