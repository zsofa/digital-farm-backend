import json
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock, Mock

import pytest

from services import parcel_service


USER_ID = 7
FARM_ID = 12
PARCEL_ID = 34
CREATED_AT = datetime(2026, 4, 1, 8, 0, tzinfo=timezone.utc)
UPDATED_AT = datetime(2026, 5, 2, 9, 30, tzinfo=timezone.utc)

GEOMETRY = {
    "type": "Polygon",
    "coordinates": [[[19, 47], [19.01, 47], [19.01, 47.01], [19, 47]]],
}


def parcel_row(name="North Field", active=True):
    return (
        PARCEL_ID,
        FARM_ID,
        name,
        Decimal("4.20"),
        json.dumps(GEOMETRY),
        CREATED_AT,
        UPDATED_AT,
        active,
        None if active else UPDATED_AT,
    )


@pytest.fixture
def parcel_data():
    return {
        "name": "  North Field  ",
        "official_area_ha": 4.2,
        "geometry": GEOMETRY,
    }


@pytest.fixture
def database(monkeypatch):
    connections = []
    monkeypatch.setattr(parcel_service, "get_connection", lambda: connections.pop(0))

    def queue_connection(*, row=None, rows=None, error=None):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = row
        cursor.fetchall.return_value = [] if rows is None else rows
        cursor.execute.side_effect = error
        connections.append(connection)
        return connection, cursor

    return queue_connection


@pytest.fixture
def soil_sources(monkeypatch):
    soil = {"source": "user", "soil_ph": 6.8}
    reference = {"source": "soilgrids", "soil_ph": 7.0}
    monkeypatch.setattr(parcel_service, "resolve_parcel_soil", Mock(return_value=soil))
    monkeypatch.setattr(parcel_service, "get_soilgrids_reference", Mock(return_value=reference))
    return soil, reference


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": ""}, "Parcel name is required."),
        ({"official_area_ha": None}, "Official area is required."),
        ({"official_area_ha": 0}, "Official area must be greater than 0."),
        ({"official_area_ha": -1}, "Official area must be greater than 0."),
        ({"geometry": None}, "Parcel geometry is required."),
        ({"geometry": {"type": "Point"}}, "Geometry must be a GeoJSON Polygon."),
    ],
)
def test_invalid_creation_data_is_rejected_before_database_access(
    monkeypatch, parcel_data, changes, message
):
    connect = Mock()
    monkeypatch.setattr(parcel_service, "get_connection", connect)

    with pytest.raises(ValueError) as error:
        parcel_service.create_parcel(USER_ID, FARM_ID, {**parcel_data, **changes})

    assert str(error.value) == message
    connect.assert_not_called()


def test_create_checks_farm_ownership_and_returns_enriched_parcel(
    database, monkeypatch, parcel_data, soil_sources
):
    ownership_connection, ownership_cursor = database(row=(1,))
    write_connection, write_cursor = database(row=parcel_row())
    resolve_county = Mock(return_value="Pest")
    monkeypatch.setattr(parcel_service, "resolve_geojson_county", resolve_county)

    result = parcel_service.create_parcel(USER_ID, FARM_ID, parcel_data)

    assert ownership_cursor.execute.call_args.args[1] == (FARM_ID, USER_ID)
    ownership_connection.close.assert_called_once_with()
    resolve_county.assert_called_once_with(GEOMETRY)

    farm_id, name, geometry_json, area = write_cursor.execute.call_args.args[1]
    assert (farm_id, name, area) == (FARM_ID, "North Field", 4.2)
    assert json.loads(geometry_json) == GEOMETRY
    write_connection.commit.assert_called_once_with()
    write_connection.close.assert_called_once_with()

    soil, reference = soil_sources
    assert result == {
        "id": PARCEL_ID,
        "farm_id": FARM_ID,
        "name": "North Field",
        "official_area_ha": 4.2,
        "geometry": GEOMETRY,
        "created_at": CREATED_AT.isoformat(),
        "updated_at": UPDATED_AT.isoformat(),
        "is_active": True,
        "deactivated_at": None,
        "county_name": "Pest",
        "soil": soil,
        "soilgrids_reference": reference,
    }


def test_create_stops_before_spatial_lookup_when_farm_is_unavailable(
    database, monkeypatch, parcel_data
):
    connection, _ = database(row=None)
    resolve_county = Mock()
    monkeypatch.setattr(parcel_service, "resolve_geojson_county", resolve_county)

    with pytest.raises(ValueError, match=r"^Farm not found: 12$"):
        parcel_service.create_parcel(USER_ID, FARM_ID, parcel_data)

    resolve_county.assert_not_called()
    connection.commit.assert_not_called()
    connection.close.assert_called_once_with()


def test_details_use_the_requested_parcel_and_user_for_growing_plans(
    database, monkeypatch, soil_sources
):
    connection, cursor = database(row=parcel_row())
    resolve_county = Mock(return_value="Pest")
    seasons = [{"id": 57, "plan_name": "Winter wheat"}]
    list_seasons = Mock(return_value=seasons)
    monkeypatch.setattr(parcel_service, "resolve_parcel_county", resolve_county)
    monkeypatch.setattr(parcel_service, "list_parcel_seasons", list_seasons)

    result = parcel_service.get_parcel_details(PARCEL_ID, USER_ID)

    assert cursor.execute.call_args.args[1] == (PARCEL_ID, USER_ID)
    resolve_county.assert_called_once_with(PARCEL_ID)
    list_seasons.assert_called_once_with(PARCEL_ID, USER_ID)
    assert result["seasons"] == seasons
    assert result["county_name"] == "Pest"
    assert (result["soil"], result["soilgrids_reference"]) == soil_sources
    connection.close.assert_called_once_with()


def test_list_includes_inactive_parcels_and_serializes_the_deactivation_date(database):
    connection, cursor = database(rows=[parcel_row(active=False)])

    result = parcel_service.list_parcels(FARM_ID, USER_ID)

    assert cursor.execute.call_args.args[1] == (FARM_ID, USER_ID)
    assert len(result) == 1
    assert result[0]["is_active"] is False
    assert result[0]["deactivated_at"] == UPDATED_AT.isoformat()
    assert result[0]["official_area_ha"] == 4.2
    assert result[0]["geometry"] == GEOMETRY
    connection.close.assert_called_once_with()


def test_update_changes_only_the_trimmed_name(database, monkeypatch, soil_sources):
    connection, cursor = database(row=parcel_row(name="East Field"))
    monkeypatch.setattr(parcel_service, "resolve_parcel_county", Mock(return_value="Pest"))

    result = parcel_service.update_parcel(
        PARCEL_ID,
        USER_ID,
        {"name": "  East Field  ", "official_area_ha": 99, "geometry": None},
    )

    assert cursor.execute.call_args.args[1] == ("East Field", PARCEL_ID, USER_ID)
    assert result["name"] == "East Field"
    assert result["official_area_ha"] == 4.2
    assert result["geometry"] == GEOMETRY
    connection.commit.assert_called_once_with()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("active", [False, True], ids=["deactivate", "reactivate"])
def test_status_change_returns_the_updated_state(database, monkeypatch, soil_sources, active):
    connection, cursor = database(row=parcel_row(active=active))
    monkeypatch.setattr(parcel_service, "resolve_parcel_county", Mock(return_value="Pest"))

    result = parcel_service.set_parcel_active(PARCEL_ID, USER_ID, active)

    assert cursor.execute.call_args.args[1] == (active, active, PARCEL_ID, USER_ID)
    assert result["is_active"] is active
    assert result["deactivated_at"] == (None if active else UPDATED_AT.isoformat())
    connection.commit.assert_called_once_with()
    connection.close.assert_called_once_with()


def test_delete_stops_before_checking_history_if_the_parcel_is_unavailable(database):
    connection, cursor = database(row=None)

    with pytest.raises(ValueError, match=r"^Parcel not found: 34$"):
        parcel_service.delete_parcel(PARCEL_ID, USER_ID)

    assert cursor.execute.call_args.args[1] == (PARCEL_ID, USER_ID)
    connection.close.assert_called_once_with()


def test_delete_preserves_parcels_with_growing_history(database):
    database(row=parcel_row())
    history_connection, history_cursor = database(row=(True,))

    with pytest.raises(ValueError, match="Set the parcel inactive instead of deleting it"):
        parcel_service.delete_parcel(PARCEL_ID, USER_ID)

    assert history_cursor.execute.call_args.args[1] == (PARCEL_ID,)
    history_connection.close.assert_called_once_with()


def test_delete_commits_for_a_parcel_without_growing_history(database):
    database(row=parcel_row())
    database(row=(False,))
    connection, cursor = database(row=(PARCEL_ID,))

    parcel_service.delete_parcel(PARCEL_ID, USER_ID)

    assert cursor.execute.call_args.args[1] == (PARCEL_ID, USER_ID)
    connection.commit.assert_called_once_with()
    connection.rollback.assert_not_called()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("operation", ["update", "deactivate"])
def test_missing_parcel_cannot_be_modified(database, operation):
    connection, _ = database(row=None)

    with pytest.raises(ValueError, match=r"^Parcel not found: 34$"):
        if operation == "update":
            parcel_service.update_parcel(PARCEL_ID, USER_ID, {"name": "East Field"})
        else:
            parcel_service.set_parcel_active(PARCEL_ID, USER_ID, False)

    connection.commit.assert_not_called()
    connection.rollback.assert_called()
    connection.close.assert_called_once_with()


def test_failed_insert_rolls_back_and_skips_soil_enrichment(database, monkeypatch, parcel_data):
    database(row=(1,))
    connection, _ = database(error=RuntimeError("Insert failed"))
    monkeypatch.setattr(parcel_service, "resolve_geojson_county", Mock(return_value="Pest"))
    resolve_soil = Mock()
    monkeypatch.setattr(parcel_service, "resolve_parcel_soil", resolve_soil)

    with pytest.raises(RuntimeError, match="Insert failed"):
        parcel_service.create_parcel(USER_ID, FARM_ID, parcel_data)

    connection.commit.assert_not_called()
    connection.rollback.assert_called_once_with()
    connection.close.assert_called_once_with()
    resolve_soil.assert_not_called()