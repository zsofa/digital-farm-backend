from unittest.mock import Mock

import pytest
from flask import Flask
from flask_jwt_extended import JWTManager, create_access_token

from routes import parcel_routes


USER_ID = 7
FARM_ID = 12
PARCEL_ID = 34
FARM_PARCELS_URL = f"/api/farms/{FARM_ID}/parcels"
PARCEL_URL = f"/api/parcels/{PARCEL_ID}"
STATUS_URL = f"{PARCEL_URL}/status"


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        JWT_SECRET_KEY="test-only-signing-key-for-parcel-routes",
    )
    JWTManager(app)
    app.register_blueprint(parcel_routes.parcel_bp)
    return app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def auth_headers(app):
    with app.app_context():
        token = create_access_token(identity=str(USER_ID))
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def parcel_data():
    return {
        "name": "North Field",
        "official_area_ha": 4.2,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[19, 47], [19.01, 47], [19.01, 47.01], [19, 47]]],
        },
    }


@pytest.mark.parametrize(
    ("method", "url", "service_name"),
    [
        ("POST", FARM_PARCELS_URL, "create_parcel"),
        ("GET", FARM_PARCELS_URL, "list_parcels"),
        ("GET", PARCEL_URL, "get_parcel_details"),
        ("PUT", PARCEL_URL, "update_parcel"),
        ("PATCH", STATUS_URL, "set_parcel_active"),
        ("DELETE", PARCEL_URL, "delete_parcel"),
    ],
)
def test_parcel_routes_require_authentication(client, monkeypatch, method, url, service_name):
    service = Mock()
    monkeypatch.setattr(parcel_routes, service_name, service)

    response = client.open(url, method=method)

    assert response.status_code == 401
    service.assert_not_called()


def test_create_uses_the_authenticated_user_and_the_farm_from_the_url(
    client, auth_headers, monkeypatch, parcel_data
):
    saved = {**parcel_data, "id": PARCEL_ID, "farm_id": FARM_ID, "is_active": True}
    create = Mock(return_value=saved)
    monkeypatch.setattr(parcel_routes, "create_parcel", create)

    response = client.post(FARM_PARCELS_URL, headers=auth_headers, json=parcel_data)

    assert response.status_code == 201
    assert response.get_json() == saved
    create.assert_called_once_with(USER_ID, FARM_ID, parcel_data)


@pytest.mark.parametrize(
    "parcels",
    [
        [],
        [
            {"id": 34, "name": "North Field", "is_active": True},
            {"id": 35, "name": "Old Field", "is_active": False},
        ],
    ],
    ids=["empty-farm", "active-and-inactive-parcels"],
)
def test_list_returns_the_farms_parcels(client, auth_headers, monkeypatch, parcels):
    list_parcels = Mock(return_value=parcels)
    monkeypatch.setattr(parcel_routes, "list_parcels", list_parcels)

    response = client.get(FARM_PARCELS_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == parcels
    list_parcels.assert_called_once_with(FARM_ID, USER_ID)


def test_read_returns_soil_and_seasons_for_the_requested_parcel(
    client, auth_headers, monkeypatch, parcel_data
):
    details = {
        **parcel_data,
        "id": PARCEL_ID,
        "farm_id": FARM_ID,
        "county_name": "Pest",
        "soil": {"source": "user", "soil_ph": 6.8},
        "soilgrids_reference": {"source": "soilgrids", "soil_ph": 7.0},
        "seasons": [{"id": 57, "plan_name": "Winter wheat"}],
    }
    read = Mock(return_value=details)
    monkeypatch.setattr(parcel_routes, "get_parcel_details", read)

    response = client.get(PARCEL_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == details
    read.assert_called_once_with(PARCEL_ID, USER_ID)


def test_update_returns_the_renamed_parcel(client, auth_headers, monkeypatch):
    changes = {"name": "East Field"}
    saved = {"id": PARCEL_ID, "farm_id": FARM_ID, **changes}
    update = Mock(return_value=saved)
    monkeypatch.setattr(parcel_routes, "update_parcel", update)

    response = client.put(PARCEL_URL, headers=auth_headers, json=changes)

    assert response.status_code == 200
    assert response.get_json() == saved
    update.assert_called_once_with(PARCEL_ID, USER_ID, changes)


@pytest.mark.parametrize("active", [False, True], ids=["deactivate", "reactivate"])
def test_status_accepts_json_booleans(client, auth_headers, monkeypatch, active):
    saved = {"id": PARCEL_ID, "is_active": active}
    set_active = Mock(return_value=saved)
    monkeypatch.setattr(parcel_routes, "set_parcel_active", set_active)

    response = client.patch(STATUS_URL, headers=auth_headers, json={"is_active": active})

    assert response.status_code == 200
    assert response.get_json() == saved
    set_active.assert_called_once_with(PARCEL_ID, USER_ID, active)


@pytest.mark.parametrize(
    ("payload", "expected_error"),
    [
        ({}, "is_active is required."),
        ({"is_active": None}, "is_active must be a boolean."),
        ({"is_active": 0}, "is_active must be a boolean."),
        ({"is_active": 1}, "is_active must be a boolean."),
        ({"is_active": "false"}, "is_active must be a boolean."),
    ],
)
def test_status_rejects_missing_or_non_boolean_values(
    client, auth_headers, monkeypatch, payload, expected_error
):
    set_active = Mock()
    monkeypatch.setattr(parcel_routes, "set_parcel_active", set_active)

    response = client.patch(STATUS_URL, headers=auth_headers, json=payload)

    assert response.status_code == 400
    assert response.get_json() == {"error": expected_error}
    set_active.assert_not_called()


@pytest.mark.parametrize(
    ("method", "url", "service_name"),
    [
        ("POST", FARM_PARCELS_URL, "create_parcel"),
        ("PUT", PARCEL_URL, "update_parcel"),
        ("PATCH", STATUS_URL, "set_parcel_active"),
    ],
)
def test_json_null_is_rejected_before_the_service_is_called(
    client, auth_headers, monkeypatch, method, url, service_name
):
    service = Mock()
    monkeypatch.setattr(parcel_routes, service_name, service)

    response = client.open(
        url,
        method=method,
        headers=auth_headers,
        data="null",
        content_type="application/json",
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "JSON body is required."}
    service.assert_not_called()


def test_create_returns_the_area_validation_error(client, auth_headers, parcel_data):
    response = client.post(
        FARM_PARCELS_URL,
        headers=auth_headers,
        json={**parcel_data, "official_area_ha": 0},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Official area must be greater than 0."}


def test_delete_returns_an_empty_response(client, auth_headers, monkeypatch):
    delete = Mock()
    monkeypatch.setattr(parcel_routes, "delete_parcel", delete)

    response = client.delete(PARCEL_URL, headers=auth_headers)

    assert response.status_code == 204
    assert response.data == b""
    delete.assert_called_once_with(PARCEL_ID, USER_ID)


@pytest.mark.parametrize(
    ("method", "url", "service_name", "payload", "expected_status"),
    [
        ("GET", PARCEL_URL, "get_parcel_details", None, 404),
        ("PUT", PARCEL_URL, "update_parcel", {"name": "East Field"}, 400),
        ("PATCH", STATUS_URL, "set_parcel_active", {"is_active": False}, 400),
        ("DELETE", PARCEL_URL, "delete_parcel", None, 404),
    ],
)
def test_missing_parcel_returns_the_status_defined_by_each_endpoint(
    client, auth_headers, monkeypatch, method, url, service_name, payload, expected_status
):
    message = f"Parcel not found: {PARCEL_ID}"
    service = Mock(side_effect=ValueError(message))
    monkeypatch.setattr(parcel_routes, service_name, service)

    response = client.open(url, method=method, headers=auth_headers, json=payload)

    assert response.status_code == expected_status
    assert response.get_json() == {"error": message}
    service.assert_called_once()