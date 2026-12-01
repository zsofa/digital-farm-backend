from unittest.mock import Mock, call

import pytest

from services import farm_sustainability_service as service


FARM_ID = 12
USER_ID = 7


def parcel(parcel_id, area, active=True):
    return {
        "id": parcel_id,
        "name": f"Field {parcel_id}",
        "official_area_ha": area,
        "is_active": active,
    }


def season(season_id, parcel_id):
    return {
        "id": season_id,
        "parcel_id": parcel_id,
        "plan_name": f"Plan {season_id}",
        "season_start_year": 2027,
        "crop": "wheat",
        "farming_strategy": "reduced",
    }


def complete_result(field, plan, overall, nitrogen, soil, ghg):
    return {
        "calculation_status": "complete",
        "parcel_season_id": plan["id"],
        "parcel": field,
        "season": plan,
        "sustainability": {
            "yield_source": "current_simulation",
            "sustainability_score": overall,
            "sustainability_score_100": round(overall * 100),
            "nitrogen": {"nitrogen_score": nitrogen},
            "soil": {"soil_health_score": soil},
            "ghg": {"ghg_score": ghg},
        },
    }


@pytest.fixture
def dependencies(monkeypatch):
    deps = Mock()
    monkeypatch.setattr(service, "ensure_farm_owned_by_user", deps.check_owner)
    monkeypatch.setattr(service, "list_parcels", deps.list_parcels)
    monkeypatch.setattr(service, "list_parcel_seasons", deps.list_seasons)
    monkeypatch.setattr(service, "calculate_parcel_season_sustainability", deps.calculate)
    return deps


def test_complete_farm_weights_each_score_by_official_area_and_excludes_inactive_parcels(
    dependencies,
):
    north = parcel(34, 2.0)
    south = parcel(35, 6.0)
    north_plan = season(57, 34)
    south_plan = season(58, 35)

    dependencies.list_parcels.return_value = [north, south, parcel(36, 100.0, active=False)]
    dependencies.list_seasons.side_effect = [[north_plan], [south_plan]]
    dependencies.calculate.side_effect = [
        complete_result(north, north_plan, 0.2, 0.3, 0.4, 0.5),
        complete_result(south, south_plan, 0.8, 0.7, 0.6, 0.9),
    ]

    result = service.calculate_farm_sustainability(FARM_ID, USER_ID, [58, 57])

    dependencies.check_owner.assert_called_once_with(FARM_ID, USER_ID)
    dependencies.list_parcels.assert_called_once_with(FARM_ID, USER_ID)
    assert dependencies.list_seasons.call_args_list == [call(34, USER_ID), call(35, USER_ID)]
    assert dependencies.calculate.call_args_list == [call(57, USER_ID), call(58, USER_ID)]

    assert result["farm_id"] == FARM_ID
    assert result["calculation_status"] == "complete"
    assert result["aggregation_method"] == "official_area_weighted"
    assert result["scores"] == pytest.approx({
        "sustainability_score": 0.65,
        "sustainability_score_100": 65,
        "nitrogen_score": 0.60,
        "nitrogen_score_100": 60,
        "soil_health_score": 0.55,
        "soil_health_score_100": 55,
        "ghg_score": 0.80,
        "ghg_score_100": 80,
    })
    assert result["summary"] == {
        "active_parcel_count": 2,
        "selected_season_count": 2,
        "complete_season_count": 2,
        "incomplete_season_count": 0,
        "parcels_without_season_count": 0,
        "parcels_without_selection_count": 0,
        "weighted_area_sum_ha": 8.0,
    }
    assert [row["parcel_season_id"] for row in result["parcel_seasons"]] == [57, 58]
    assert result["parcels_without_season"] == []
    assert result["parcels_without_selection"] == []


def test_partial_farm_distinguishes_incomplete_plans_unselected_plans_and_missing_plans(
    dependencies,
):
    north = parcel(34, 2.0)
    north_plan = season(57, 34)
    dependencies.list_parcels.return_value = [
        north, parcel(35, 8.0), parcel(36, 4.0), parcel(37, 3.0),
    ]
    dependencies.list_seasons.side_effect = [
        [north_plan],
        [season(58, 35)],
        [season(59, 36), season(60, 36)],
        [],
    ]
    dependencies.calculate.side_effect = [
        complete_result(north, north_plan, 0.8, 0.7, 0.9, 0.6),
        {"calculation_status": "incomplete", "missing_inputs": ["soil_ph", "machine_use"]},
    ]

    result = service.calculate_farm_sustainability(FARM_ID, USER_ID, [57, 58])

    assert result["calculation_status"] == "partial"
    assert result["summary"] == {
        "active_parcel_count": 4,
        "selected_season_count": 2,
        "complete_season_count": 1,
        "incomplete_season_count": 1,
        "parcels_without_season_count": 1,
        "parcels_without_selection_count": 1,
        "weighted_area_sum_ha": 2.0,
    }
    complete, incomplete = result["parcel_seasons"]
    assert complete["yield_source"] == "current_simulation"
    assert result["scores"] == pytest.approx(complete["scores"])
    assert incomplete == {
        "parcel_season_id": 58,
        "parcel_id": 35,
        "parcel_name": "Field 35",
        "official_area_ha": 8.0,
        "plan_name": "Plan 58",
        "season_start_year": 2027,
        "crop": "wheat",
        "farming_strategy": "reduced",
        "calculation_status": "incomplete",
        "missing_inputs": ["soil_ph", "machine_use"],
        "scores": None,
    }
    assert result["parcels_without_selection"] == [{
        "parcel_id": 36,
        "parcel_name": "Field 36",
        "official_area_ha": 4.0,
        "available_season_ids": [59, 60],
    }]
    assert result["parcels_without_season"] == [{
        "parcel_id": 37,
        "parcel_name": "Field 37",
        "official_area_ha": 3.0,
    }]


@pytest.mark.parametrize("selected", [[], [57]], ids=["no-selection", "only-incomplete-plan"])
def test_farm_score_is_unavailable_when_no_selected_plan_is_complete(dependencies, selected):
    dependencies.list_parcels.return_value = [parcel(34, 4.0)]
    dependencies.list_seasons.return_value = [season(57, 34)]
    dependencies.calculate.return_value = {
        "calculation_status": "incomplete",
        "missing_inputs": ["machine_use"],
    }

    result = service.calculate_farm_sustainability(FARM_ID, USER_ID, selected)

    assert result["calculation_status"] == "unavailable"
    assert result["scores"] is None
    assert result["summary"]["weighted_area_sum_ha"] == 0
    assert result["summary"]["selected_season_count"] == len(selected)
    assert result["summary"]["incomplete_season_count"] == len(selected)
    assert result["summary"]["parcels_without_selection_count"] == 1 - len(selected)
    assert dependencies.calculate.call_count == len(selected)


@pytest.mark.parametrize(
    ("selected", "message"),
    [
        (None, "parcel_season_ids must be a list."),
        ([57, 57], "Duplicate parcel season IDs are not allowed."),
        (["57"], "Each parcel season ID must be an integer."),
        ([999], "Parcel season does not belong to an active parcel of this farm: 999"),
        ([57, 58], "Only one growing season can be selected per parcel."),
    ],
)
def test_invalid_selection_is_rejected_before_any_plan_is_calculated(
    dependencies, selected, message
):
    dependencies.list_parcels.return_value = [parcel(34, 4.0)]
    dependencies.list_seasons.return_value = [season(57, 34), season(58, 34)]

    with pytest.raises(ValueError) as error:
        service.calculate_farm_sustainability(FARM_ID, USER_ID, selected)

    assert str(error.value) == message
    dependencies.calculate.assert_not_called()


def test_zero_total_area_has_no_weighted_score():
    assert service.calculate_weighted_scores([{
        "official_area_ha": 0.0,
        "sustainability_score": 0.8,
        "nitrogen_score": 0.7,
        "soil_health_score": 0.9,
        "ghg_score": 0.6,
    }]) is None


def test_failed_ownership_check_stops_before_loading_farm_data(dependencies):
    dependencies.check_owner.side_effect = ValueError("Farm not found: 12")

    with pytest.raises(ValueError, match=r"^Farm not found: 12$"):
        service.calculate_farm_sustainability(FARM_ID, USER_ID, [])

    dependencies.check_owner.assert_called_once_with(FARM_ID, USER_ID)
    dependencies.list_parcels.assert_not_called()
    dependencies.list_seasons.assert_not_called()
    dependencies.calculate.assert_not_called()