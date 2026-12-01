import sqlite3
from unittest.mock import MagicMock

import pytest

from services import authorization_service as service


OWNER_ID = 7
OTHER_USER_ID = 8

OWNERSHIP_CHECKS = [
    pytest.param(service.ensure_parcel_owned_by_user, 34, "Parcel", id="parcel"),
    pytest.param(service.ensure_parcel_season_owned_by_user, 57, "Parcel season", id="season"),
    pytest.param(service.ensure_simulation_owned_by_user, 81, "Simulation", id="simulation"),
]


@pytest.fixture
def database(monkeypatch):
    db = sqlite3.connect(":memory:")
    try:
        db.execute("ATTACH DATABASE ':memory:' AS app")
        db.executescript("""
            CREATE TABLE app.farm (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL
            );
            CREATE TABLE app.parcel (
                id INTEGER PRIMARY KEY,
                farm_id INTEGER NOT NULL
            );
            CREATE TABLE app.parcel_season (
                id INTEGER PRIMARY KEY,
                parcel_id INTEGER NOT NULL
            );
            CREATE TABLE app.yield_simulation (
                id INTEGER PRIMARY KEY,
                parcel_season_id INTEGER NOT NULL
            );

            INSERT INTO app.farm VALUES (12, 7), (19, 8);
            INSERT INTO app.parcel VALUES (34, 12), (35, 19);
            INSERT INTO app.parcel_season VALUES (57, 34), (58, 35);
            INSERT INTO app.yield_simulation VALUES (81, 57), (82, 58);
        """)

        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        sql_cursor = db.cursor()

        def execute(query, params):
            return sql_cursor.execute(query.replace("%s", "?"), params)

        cursor.execute.side_effect = execute
        cursor.fetchone.side_effect = sql_cursor.fetchone
        monkeypatch.setattr(service, "get_connection", lambda: connection)

        yield connection, cursor
    finally:
        db.close()


@pytest.mark.parametrize(("check_owner", "resource_id", "label"), OWNERSHIP_CHECKS)
def test_owner_can_access_a_resource_linked_to_their_farm(
    database, check_owner, resource_id, label
):
    connection, _ = database

    check_owner(resource_id, OWNER_ID)

    connection.close.assert_called_once_with()


@pytest.mark.parametrize(("check_owner", "resource_id", "label"), OWNERSHIP_CHECKS)
def test_another_farm_owner_receives_the_same_error_as_for_a_missing_resource(
    database, check_owner, resource_id, label
):
    connection, _ = database

    with pytest.raises(ValueError) as other_owner_error:
        check_owner(resource_id, OTHER_USER_ID)

    missing_id = 999
    with pytest.raises(ValueError) as missing_resource_error:
        check_owner(missing_id, OWNER_ID)

    assert str(other_owner_error.value) == f"{label} not found: {resource_id}"
    assert str(missing_resource_error.value) == f"{label} not found: {missing_id}"
    assert connection.close.call_count == 2


@pytest.mark.parametrize(("check_owner", "resource_id", "label"), OWNERSHIP_CHECKS)
@pytest.mark.parametrize("failure_point", ["execute", "fetchone"])
def test_database_errors_propagate_and_the_connection_is_closed(
    database, check_owner, resource_id, label, failure_point
):
    connection, cursor = database
    failure = RuntimeError("Database unavailable")
    getattr(cursor, failure_point).side_effect = failure

    with pytest.raises(RuntimeError) as error:
        check_owner(resource_id, OWNER_ID)

    assert error.value is failure
    connection.close.assert_called_once_with()