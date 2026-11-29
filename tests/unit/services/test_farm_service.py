import json
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock, Mock

import pytest

from db.connection import get_connection
from services import farm_service


USER_ID = 7
FARM_ID = 12
CREATED_AT = datetime(2026, 4, 1, 8, 0, tzinfo=timezone.utc)
UPDATED_AT = datetime(2026, 5, 2, 9, 30, tzinfo=timezone.utc)


@pytest.fixture
def farm_data():
    return {
        "name": "River Farm",
        "county_name": "Pest",
        "activity_type": "mixed",
    }


@pytest.fixture
def farm_row():
    return (
        FARM_ID,
        "River Farm",
        "Pest",
        "mixed",
        None,
        None,
        CREATED_AT,
        UPDATED_AT,
    )


@pytest.fixture
def database(monkeypatch):
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(farm_service, "get_connection", Mock(return_value=connection))
    return connection, cursor


@pytest.mark.parametrize("activity", ["crop_production", "livestock", "mixed"])
@pytest.mark.parametrize("legal_form", [None, "individual", "family_farm", "company", "other"])
def test_accepts_supported_activity_types_and_legal_forms(farm_data, activity, legal_form):
    farm_service.validate_farm_data({
        **farm_data,
        "activity_type": activity,
        "legal_form": legal_form,
    })


@pytest.mark.parametrize(
    ("changes", "expected_error"),
    [
        ({"name": ""}, "Farm name is required."),
        ({"county_name": None}, "County is required."),
        ({"activity_type": "unknown"}, "Invalid activity type."),
        ({"legal_form": "unknown"}, "Invalid legal form."),
    ],
)
def test_invalid_writes_are_rejected_before_opening_a_connection(
    monkeypatch, farm_data, changes, expected_error
):
    connect = Mock()
    monkeypatch.setattr(farm_service, "get_connection", connect)
    invalid_data = {**farm_data, **changes}

    with pytest.raises(ValueError) as create_error:
        farm_service.create_farm(USER_ID, invalid_data)

    with pytest.raises(ValueError) as update_error:
        farm_service.update_farm(FARM_ID, USER_ID, invalid_data)

    assert str(create_error.value) == expected_error
    assert str(update_error.value) == expected_error
    connect.assert_not_called()


def test_create_commits_optional_fields_as_null_and_serializes_timestamps(
    database, farm_data, farm_row
):
    connection, cursor = database
    cursor.fetchone.return_value = farm_row

    result = farm_service.create_farm(USER_ID, farm_data)

    assert cursor.execute.call_args.args[1] == (
        USER_ID, "River Farm", "Pest", "mixed", None, None,
    )
    assert result == {
        "id": FARM_ID,
        **farm_data,
        "legal_form": None,
        "description": None,
        "created_at": CREATED_AT.isoformat(),
        "updated_at": UPDATED_AT.isoformat(),
    }
    connection.commit.assert_called_once_with()
    connection.rollback.assert_not_called()
    connection.close.assert_called_once_with()


def test_get_farm_uses_both_identifiers(database, farm_row):
    connection, cursor = database
    cursor.fetchone.return_value = farm_row

    result = farm_service.get_farm(FARM_ID, USER_ID)

    assert cursor.execute.call_args.args[1] == (FARM_ID, USER_ID)
    assert result["id"] == FARM_ID
    assert result["name"] == "River Farm"
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("empty", [False, True], ids=["multiple-farms", "no-farms"])
def test_list_farms_returns_the_requested_users_rows(database, farm_row, empty):
    connection, cursor = database
    second_row = (19, "South Farm", *farm_row[2:])
    cursor.fetchall.return_value = [] if empty else [farm_row, second_row]

    result = farm_service.list_farms(USER_ID)

    assert cursor.execute.call_args.args[1] == (USER_ID,)
    assert [farm["id"] for farm in result] == ([] if empty else [FARM_ID, 19])
    connection.close.assert_called_once_with()


def test_update_returns_the_saved_values(database, farm_data, farm_row):
    connection, cursor = database
    changes = {**farm_data, "name": "Hill Farm", "legal_form": "company", "description": "Dairy"}
    cursor.fetchone.return_value = (
        FARM_ID, "Hill Farm", "Pest", "mixed", "company", "Dairy", *farm_row[6:],
    )

    result = farm_service.update_farm(FARM_ID, USER_ID, changes)

    assert cursor.execute.call_args.args[1] == (
        "Hill Farm", "Pest", "mixed", "company", "Dairy", FARM_ID, USER_ID,
    )
    assert {key: result[key] for key in changes} == changes
    connection.commit.assert_called_once_with()
    connection.close.assert_called_once_with()


def test_delete_commits_when_the_farm_is_found(database):
    connection, cursor = database
    cursor.fetchone.return_value = (FARM_ID,)

    farm_service.delete_farm(FARM_ID, USER_ID)

    assert cursor.execute.call_args.args[1] == (FARM_ID, USER_ID)
    connection.commit.assert_called_once_with()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("operation", ["get", "update", "delete"])
def test_missing_farm_raises_without_committing(database, farm_data, operation):
    connection, cursor = database
    cursor.fetchone.return_value = None

    with pytest.raises(ValueError, match=r"^Farm not found: 12$"):
        if operation == "get":
            farm_service.get_farm(FARM_ID, USER_ID)
        elif operation == "update":
            farm_service.update_farm(FARM_ID, USER_ID, farm_data)
        else:
            farm_service.delete_farm(FARM_ID, USER_ID)

    connection.commit.assert_not_called()
    if operation != "get":
        connection.rollback.assert_called()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("operation", ["create", "update", "delete"])
def test_failed_write_rolls_back_and_closes_the_connection(database, farm_data, operation):
    connection, cursor = database
    cursor.execute.side_effect = RuntimeError("Database unavailable")

    with pytest.raises(RuntimeError, match="Database unavailable"):
        if operation == "create":
            farm_service.create_farm(USER_ID, farm_data)
        elif operation == "update":
            farm_service.update_farm(FARM_ID, USER_ID, farm_data)
        else:
            farm_service.delete_farm(FARM_ID, USER_ID)

    connection.rollback.assert_called_once_with()
    connection.commit.assert_not_called()
    connection.close.assert_called_once_with()


def test_details_include_inactive_parcels_and_round_the_combined_area(database, monkeypatch):
    connection, cursor = database
    geometry = {"type": "Polygon", "coordinates": [[[19, 47], [20, 47], [20, 48], [19, 47]]]}
    encoded_geometry = json.dumps(geometry)
    cursor.fetchall.return_value = [
        (34, "North Field", Decimal("2.1234"), encoded_geometry, True, None),
        (35, "Old Field", Decimal("1.2344"), encoded_geometry, False, UPDATED_AT),
    ]
    get_farm = Mock(return_value={"id": FARM_ID, "name": "River Farm"})
    monkeypatch.setattr(farm_service, "get_farm", get_farm)
    monkeypatch.setattr(farm_service, "resolve_parcel_county", {34: "Pest", 35: "Fejér"}.__getitem__)

    result = farm_service.get_farm_details(FARM_ID, USER_ID)

    get_farm.assert_called_once_with(FARM_ID, USER_ID)
    assert cursor.execute.call_args.args[1] == (FARM_ID,)
    assert result["parcel_count"] == 2
    assert result["total_area_ha"] == 3.358
    assert result["parcels"] == [
        {
            "id": 34,
            "name": "North Field",
            "official_area_ha": 2.1234,
            "county_name": "Pest",
            "geometry": geometry,
            "is_active": True,
            "deactivated_at": None,
        },
        {
            "id": 35,
            "name": "Old Field",
            "official_area_ha": 1.2344,
            "county_name": "Fejér",
            "geometry": geometry,
            "is_active": False,
            "deactivated_at": UPDATED_AT.isoformat(),
        },
    ]
    connection.close.assert_called_once_with()


def test_details_stop_before_querying_parcels_when_the_farm_is_unavailable(monkeypatch):
    get_farm = Mock(side_effect=ValueError("Farm not found: 12"))
    connect = Mock()
    monkeypatch.setattr(farm_service, "get_farm", get_farm)
    monkeypatch.setattr(farm_service, "get_connection", connect)

    with pytest.raises(ValueError, match=r"^Farm not found: 12$"):
        farm_service.get_farm_details(FARM_ID, USER_ID)

    get_farm.assert_called_once_with(FARM_ID, USER_ID)
    connect.assert_not_called()