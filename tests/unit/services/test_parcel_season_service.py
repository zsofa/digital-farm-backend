from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock, Mock

import pytest

from services import parcel_season_service as service


USER_ID = 7
PARCEL_ID = 34
SEASON_ID = 57
CREATED_AT = datetime(2026, 4, 1, 8, 0, tzinfo=timezone.utc)
UPDATED_AT = datetime(2026, 4, 2, 9, 30, tzinfo=timezone.utc)


@pytest.fixture
def plan():
    return {
        "plan_name": "  Baseline  ",
        "crop": "maize",
        "farming_strategy": "reduced",
        "is_irrigated": False,
        "machine_use": "low",
        "fertilizer_type": "CAN",
        "fertilizer_quantity_kg_ha": "120.5",
    }


def season_row(name="Baseline"):
    return (
        SEASON_ID, PARCEL_ID, name, 2027, "maize", "reduced",
        False, "low", "CAN", Decimal("120.5"), CREATED_AT, UPDATED_AT,
    )


@pytest.fixture
def database(monkeypatch):
    connections = []
    connect = Mock(side_effect=lambda: connections.pop(0))
    monkeypatch.setattr(service, "get_connection", connect)

    def queue(*, row=None, rows=()):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = row
        cursor.fetchall.return_value = list(rows)
        connections.append(connection)
        return connection, cursor

    return queue


@pytest.fixture
def ownership(monkeypatch):
    checks = Mock()
    monkeypatch.setattr(service, "ensure_parcel_owned_by_user", checks.parcel)
    monkeypatch.setattr(service, "ensure_parcel_season_owned_by_user", checks.season)
    return checks


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"plan_name": None}, "Plan name is required."),
        ({"plan_name": "   "}, "Plan name is required."),
        ({"plan_name": "A" * 81}, "Plan name cannot exceed 80 characters."),
        ({"crop": "rye"}, "Invalid crop."),
        ({"season_start_year": 2027}, "Season start year is determined automatically."),
        ({"farming_strategy": "unknown"}, "Invalid farming strategy."),
        ({"is_irrigated": 1}, "is_irrigated must be true or false."),
        ({"machine_use": "unknown"}, "Invalid machine use."),
        ({"fertilizer_type": "unknown"}, "Invalid fertilizer type."),
        ({"fertilizer_quantity_kg_ha": "many"}, "Fertilizer quantity must be numeric."),
        ({"fertilizer_quantity_kg_ha": -1}, "Fertilizer quantity cannot be negative."),
        (
            {"fertilizer_type": None},
            "Fertilizer type is required when fertilizer quantity is provided.",
        ),
        (
            {"fertilizer_quantity_kg_ha": None},
            "Fertilizer quantity is required when a fertilizer type is selected.",
        ),
    ],
)
def test_create_validation_rejects_invalid_plan_data(plan, changes, message):
    with pytest.raises(ValueError) as error:
        service.validate_create_data({**plan, **changes})

    assert str(error.value) == message


@pytest.mark.parametrize(
    ("fertilizer", "quantity", "expected"),
    [(None, None, None), (None, 0, None), ("CAN", 0, 0.0), ("urea", "12.5", 12.5)],
)
def test_create_validation_normalizes_the_name_and_fertilizer_quantity(
    plan, fertilizer, quantity, expected
):
    result = service.validate_create_data({
        **plan,
        "plan_name": f"  {'A' * 80}  ",
        "fertilizer_type": fertilizer,
        "fertilizer_quantity_kg_ha": quantity,
    })

    assert result["plan_name"] == "A" * 80
    assert result["fertilizer_type"] == fertilizer
    assert result["fertilizer_quantity_kg_ha"] == expected


def test_create_uses_the_resolved_year_and_returns_the_saved_plan(
    database, ownership, monkeypatch, plan
):
    resolve_target = Mock(return_value={"season_start_year": 2027})
    monkeypatch.setattr(service, "resolve_next_full_season", resolve_target)
    database(row=(True,))
    _, uniqueness_cursor = database(row=None)
    connection, write_cursor = database(row=season_row())

    result = service.create_parcel_season(PARCEL_ID, USER_ID, plan)

    ownership.parcel.assert_called_once_with(PARCEL_ID, USER_ID)
    resolve_target.assert_called_once_with("maize")
    assert uniqueness_cursor.execute.call_args.args[1] == (PARCEL_ID, 2027, "maize", "Baseline")
    assert write_cursor.execute.call_args.args[1] == (
        PARCEL_ID, "Baseline", 2027, "maize", "reduced", False, "low", "CAN", 120.5,
    )
    assert result == {
        "id": SEASON_ID,
        "parcel_id": PARCEL_ID,
        "plan_name": "Baseline",
        "season_start_year": 2027,
        "crop": "maize",
        "farming_strategy": "reduced",
        "is_irrigated": False,
        "machine_use": "low",
        "fertilizer_type": "CAN",
        "fertilizer_quantity_kg_ha": 120.5,
        "created_at": CREATED_AT.isoformat(),
        "updated_at": UPDATED_AT.isoformat(),
    }
    connection.commit.assert_called_once_with()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("row", "message"),
    [(None, "Parcel not found: 34"), ((False,), "Inactive parcels cannot be modified.")],
)
def test_create_stops_before_resolving_a_season_for_an_unavailable_parcel(
    database, ownership, monkeypatch, plan, row, message
):
    resolve_target = Mock()
    monkeypatch.setattr(service, "resolve_next_full_season", resolve_target)
    connection, _ = database(row=row)

    with pytest.raises(ValueError) as error:
        service.create_parcel_season(PARCEL_ID, USER_ID, plan)

    assert str(error.value) == message
    ownership.parcel.assert_called_once_with(PARCEL_ID, USER_ID)
    resolve_target.assert_not_called()
    connection.close.assert_called_once_with()


def test_duplicate_plan_name_stops_creation_before_insert(database, ownership, monkeypatch, plan):
    monkeypatch.setattr(service, "resolve_next_full_season", lambda _: {"season_start_year": 2027})
    database(row=(True,))
    connection, cursor = database(row=(99,))

    with pytest.raises(ValueError, match="already exists for this crop and season"):
        service.create_parcel_season(PARCEL_ID, USER_ID, plan)

    query, params = cursor.execute.call_args.args
    assert "lower(plan_name) = lower(%s)" in " ".join(query.lower().split())
    assert params == (PARCEL_ID, 2027, "maize", "Baseline")
    connection.commit.assert_not_called()
    connection.close.assert_called_once_with()


def test_update_preserves_crop_and_year_and_excludes_the_current_plan_from_name_checks(
    database, ownership, plan
):
    database(row=season_row())
    database(row=(True,))
    _, uniqueness_cursor = database(row=None)
    connection, write_cursor = database(row=season_row("Alternative"))

    result = service.update_parcel_season(
        SEASON_ID,
        USER_ID,
        {**plan, "plan_name": " Alternative ", "crop": "barley", "season_start_year": 2030},
    )

    ownership.season.assert_called_once_with(SEASON_ID, USER_ID)
    query, params = uniqueness_cursor.execute.call_args.args
    assert "id <> %s" in query
    assert params == (PARCEL_ID, 2027, "maize", "Alternative", SEASON_ID)
    assert write_cursor.execute.call_args.args[1] == (
        "Alternative", "reduced", False, "low", "CAN", 120.5, SEASON_ID,
    )
    assert result["plan_name"] == "Alternative"
    assert result["crop"] == "maize"
    assert result["season_start_year"] == 2027
    connection.commit.assert_called_once_with()
    connection.close.assert_called_once_with()


def test_details_return_simulations_for_the_requested_season(database, ownership, monkeypatch):
    database(row=season_row())
    history = [{"simulation_id": 81, "status": "current"}]
    list_simulations = Mock(return_value=history)
    monkeypatch.setattr(service, "list_simulations_for_parcel_season", list_simulations)

    result = service.get_parcel_season_details(SEASON_ID, USER_ID)

    ownership.season.assert_called_once_with(SEASON_ID, USER_ID)
    list_simulations.assert_called_once_with(SEASON_ID)
    assert result["id"] == SEASON_ID
    assert result["simulations"] == history


def test_missing_season_stops_before_loading_simulations(database, ownership, monkeypatch):
    connection, _ = database(row=None)
    list_simulations = Mock()
    monkeypatch.setattr(service, "list_simulations_for_parcel_season", list_simulations)

    with pytest.raises(ValueError, match=r"^Parcel season not found: 57$"):
        service.get_parcel_season_details(SEASON_ID, USER_ID)

    list_simulations.assert_not_called()
    connection.close.assert_called_once_with()


def test_list_checks_parcel_ownership_and_returns_an_empty_list_for_no_plans(database, ownership):
    connection, cursor = database(rows=[])

    assert service.list_parcel_seasons(PARCEL_ID, USER_ID) == []

    ownership.parcel.assert_called_once_with(PARCEL_ID, USER_ID)
    assert cursor.execute.call_args.args[1] == (PARCEL_ID,)
    connection.close.assert_called_once_with()


def test_delete_preserves_a_plan_with_simulation_history(database, ownership, monkeypatch):
    database(row=season_row())
    database(row=(True,))
    history = Mock(return_value=[{"simulation_id": 81}])
    monkeypatch.setattr(service, "list_simulations_for_parcel_season", history)

    with pytest.raises(ValueError, match="has simulation history and cannot be deleted"):
        service.delete_parcel_season(SEASON_ID, USER_ID)

    ownership.season.assert_called_once_with(SEASON_ID, USER_ID)
    history.assert_called_once_with(SEASON_ID)


def test_delete_commits_for_an_active_parcel_plan_without_history(database, ownership, monkeypatch):
    database(row=season_row())
    database(row=(True,))
    connection, cursor = database(row=(SEASON_ID,))
    monkeypatch.setattr(service, "list_simulations_for_parcel_season", lambda _: [])

    service.delete_parcel_season(SEASON_ID, USER_ID)

    assert cursor.execute.call_args.args[1] == (SEASON_ID,)
    connection.commit.assert_called_once_with()
    connection.rollback.assert_not_called()
    connection.close.assert_called_once_with()


def test_failed_update_rolls_back_and_closes_the_write_connection(database, ownership, plan):
    database(row=season_row())
    database(row=(True,))
    database(row=None)
    connection, cursor = database()
    cursor.execute.side_effect = RuntimeError("Update failed")

    with pytest.raises(RuntimeError, match="Update failed"):
        service.update_parcel_season(SEASON_ID, USER_ID, plan)

    connection.commit.assert_not_called()
    connection.rollback.assert_called_once_with()
    connection.close.assert_called_once_with()