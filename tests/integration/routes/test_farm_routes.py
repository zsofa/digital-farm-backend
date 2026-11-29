from unittest.mock import Mock

import pytest
from flask import Flask
from flask_jwt_extended import JWTManager, create_access_token

from routes import farm_routes


FARMS_URL = "/api/farms"
FARM_URL = "/api/farms/12"
USER_ID = 7
FARM_ID = 12


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        JWT_SECRET_KEY="test-only-signing-key-for-farm-routes",
    )
    JWTManager(app)
    app.register_blueprint(farm_routes.farm_bp)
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
def farm_data():
    return {
        "name": "River Farm",
        "county_name": "Pest",
        "activity_type": "mixed",
        "legal_form": "family_farm",
        "description": None,
    }


@pytest.mark.parametrize(
    ("method", "url", "service_name"),
    [
        ("GET", FARMS_URL, "list_farms"),
        ("POST", FARMS_URL, "create_farm"),
        ("GET", FARM_URL, "get_farm_details"),
        ("PUT", FARM_URL, "update_farm"),
        ("DELETE", FARM_URL, "delete_farm"),
    ],
)
def test_farm_routes_require_authentication(client, monkeypatch, method, url, service_name):
    service = Mock()
    monkeypatch.setattr(farm_routes, service_name, service)

    response = client.open(url, method=method)

    assert response.status_code == 401
    service.assert_not_called()


def test_create_returns_the_new_farm_and_uses_the_authenticated_user(
    client, auth_headers, farm_data, monkeypatch
):
    saved = {"id": FARM_ID, **farm_data}
    create = Mock(return_value=saved)
    monkeypatch.setattr(farm_routes, "create_farm", create)

    response = client.post(FARMS_URL, json=farm_data, headers=auth_headers)

    assert response.status_code == 201
    assert response.get_json() == saved
    create.assert_called_once_with(USER_ID, farm_data)


@pytest.mark.parametrize("empty", [False, True], ids=["multiple-farms", "no-farms"])
def test_list_returns_the_authenticated_users_farms(client, auth_headers, monkeypatch, empty):
    farms = [] if empty else [
        {"id": 12, "name": "River Farm"},
        {"id": 19, "name": "South Farm"},
    ]
    list_farms = Mock(return_value=farms)
    monkeypatch.setattr(farm_routes, "list_farms", list_farms)

    response = client.get(FARMS_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == farms
    list_farms.assert_called_once_with(USER_ID)


def test_read_returns_parcel_details_for_the_requested_farm(
    client, auth_headers, farm_data, monkeypatch
):
    details = {
        **farm_data,
        "id": FARM_ID,
        "parcel_count": 1,
        "total_area_ha": 4.2,
        "parcels": [{"id": 34, "name": "North Field", "official_area_ha": 4.2}],
    }
    get_details = Mock(return_value=details)
    monkeypatch.setattr(farm_routes, "get_farm_details", get_details)

    response = client.get(FARM_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == details
    get_details.assert_called_once_with(FARM_ID, USER_ID)


def test_update_passes_the_route_id_and_returns_the_saved_farm(
    client, auth_headers, farm_data, monkeypatch
):
    changes = {**farm_data, "name": "Hill Farm", "legal_form": "company"}
    saved = {"id": FARM_ID, **changes}
    update = Mock(return_value=saved)
    monkeypatch.setattr(farm_routes, "update_farm", update)

    response = client.put(FARM_URL, json=changes, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == saved
    update.assert_called_once_with(FARM_ID, USER_ID, changes)


def test_delete_returns_no_content(client, auth_headers, monkeypatch):
    delete = Mock()
    monkeypatch.setattr(farm_routes, "delete_farm", delete)

    response = client.delete(FARM_URL, headers=auth_headers)

    assert response.status_code == 204
    assert response.data == b""
    delete.assert_called_once_with(FARM_ID, USER_ID)


@pytest.mark.parametrize(
    ("method", "url", "service_name"),
    [
        ("POST", FARMS_URL, "create_farm"),
        ("PUT", FARM_URL, "update_farm"),
    ],
)
def test_json_null_is_rejected_before_calling_the_service(
    client, auth_headers, monkeypatch, method, url, service_name
):
    service = Mock()
    monkeypatch.setattr(farm_routes, service_name, service)

    response = client.open(
        url,
        method=method,
        data="null",
        content_type="application/json",
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "JSON body is required."}
    service.assert_not_called()


@pytest.mark.parametrize(("method", "url"), [("POST", FARMS_URL), ("PUT", FARM_URL)])
def test_invalid_farm_data_returns_the_service_validation_error(
    client, auth_headers, farm_data, method, url
):
    response = client.open(
        url,
        method=method,
        json={**farm_data, "activity_type": "unknown"},
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Invalid activity type."}


@pytest.mark.parametrize(
    ("method", "service_name", "expected_status"),
    [
        ("GET", "get_farm_details", 404),
        ("PUT", "update_farm", 400),
        ("DELETE", "delete_farm", 404),
    ],
)
def test_missing_farm_returns_the_endpoint_specific_status(
    client, auth_headers, farm_data, monkeypatch, method, service_name, expected_status
):
    service = Mock(side_effect=ValueError("Farm not found: 12"))
    monkeypatch.setattr(farm_routes, service_name, service)

    if method == "PUT":
        response = client.put(FARM_URL, json=farm_data, headers=auth_headers)
        service.assert_called_once_with(FARM_ID, USER_ID, farm_data)
    else:
        response = client.open(FARM_URL, method=method, headers=auth_headers)
        service.assert_called_once_with(FARM_ID, USER_ID)

    assert response.status_code == expected_status
    assert response.get_json() == {"error": "Farm not found: 12"}