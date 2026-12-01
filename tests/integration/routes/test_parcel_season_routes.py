from unittest.mock import Mock

import pytest
from flask import Flask
from flask_jwt_extended import JWTManager, create_access_token

from routes import parcel_season_routes


USER_ID = 7
PARCEL_ID = 34
SEASON_ID = 57
PARCEL_SEASONS_URL = f"/api/parcels/{PARCEL_ID}/seasons"
SEASON_URL = f"/api/parcel-seasons/{SEASON_ID}"


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        JWT_SECRET_KEY="test-only-signing-key-for-parcel-season-routes",
    )
    JWTManager(app)
    app.register_blueprint(parcel_season_routes.parcel_season_bp)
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
def management():
    return {
        "plan_name": "Baseline",
        "farming_strategy": "reduced",
        "is_irrigated": False,
        "machine_use": "low",
        "fertilizer_type": "CAN",
        "fertilizer_quantity_kg_ha": 120,
    }


@pytest.fixture
def season(management):
    return {
        **management,
        "id": SEASON_ID,
        "parcel_id": PARCEL_ID,
        "crop": "wheat",
        "season_start_year": 2027,
        "created_at": "2026-09-01T08:00:00+00:00",
        "updated_at": "2026-09-01T08:00:00+00:00",
    }


@pytest.mark.parametrize(
    ("method", "url", "service_name"),
    [
        ("POST", PARCEL_SEASONS_URL, "create_parcel_season"),
        ("GET", PARCEL_SEASONS_URL, "list_parcel_seasons"),
        ("GET", SEASON_URL, "get_parcel_season_details"),
        ("PUT", SEASON_URL, "update_parcel_season"),
        ("DELETE", SEASON_URL, "delete_parcel_season"),
    ],
)
def test_authentication_is_required_before_calling_the_service(
    client, monkeypatch, method, url, service_name
):
    service = Mock()
    monkeypatch.setattr(parcel_season_routes, service_name, service)

    response = client.open(url, method=method)

    assert response.status_code == 401
    service.assert_not_called()


def test_create_returns_the_saved_plan_with_its_assigned_season_year(
    client, auth_headers, monkeypatch, management, season
):
    payload = {**management, "crop": "wheat"}
    create = Mock(return_value=season)
    monkeypatch.setattr(parcel_season_routes, "create_parcel_season", create)

    response = client.post(PARCEL_SEASONS_URL, headers=auth_headers, json=payload)

    assert response.status_code == 201
    assert response.get_json() == season
    create.assert_called_once_with(PARCEL_ID, USER_ID, payload)


@pytest.mark.parametrize("has_plans", [False, True], ids=["empty", "multiple-plans"])
def test_list_returns_the_plans_for_the_requested_parcel(
    client, auth_headers, monkeypatch, season, has_plans
):
    plans = [season, {**season, "id": 58, "plan_name": "Alternative"}] if has_plans else []
    list_plans = Mock(return_value=plans)
    monkeypatch.setattr(parcel_season_routes, "list_parcel_seasons", list_plans)

    response = client.get(PARCEL_SEASONS_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == plans
    list_plans.assert_called_once_with(PARCEL_ID, USER_ID)


def test_read_returns_the_plan_with_its_simulation_history(
    client, auth_headers, monkeypatch, season
):
    details = {
        **season,
        "simulations": [
            {"simulation_id": 81, "simulation_number": 1, "status": "outdated"},
            {"simulation_id": 93, "simulation_number": 2, "status": "current"},
        ],
    }
    read = Mock(return_value=details)
    monkeypatch.setattr(parcel_season_routes, "get_parcel_season_details", read)

    response = client.get(SEASON_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == details
    read.assert_called_once_with(SEASON_ID, USER_ID)


def test_update_passes_management_changes_and_returns_the_saved_plan(
    client, auth_headers, monkeypatch, management, season
):
    changes = {
        **management,
        "plan_name": "No fertilizer",
        "is_irrigated": True,
        "fertilizer_type": None,
        "fertilizer_quantity_kg_ha": None,
    }
    updated = {**season, **changes, "updated_at": "2026-09-02T09:30:00+00:00"}
    update = Mock(return_value=updated)
    monkeypatch.setattr(parcel_season_routes, "update_parcel_season", update)

    response = client.put(SEASON_URL, headers=auth_headers, json=changes)

    assert response.status_code == 200
    assert response.get_json() == updated
    update.assert_called_once_with(SEASON_ID, USER_ID, changes)


def test_delete_returns_no_content(client, auth_headers, monkeypatch):
    delete = Mock()
    monkeypatch.setattr(parcel_season_routes, "delete_parcel_season", delete)

    response = client.delete(SEASON_URL, headers=auth_headers)

    assert response.status_code == 204
    assert response.data == b""
    delete.assert_called_once_with(SEASON_ID, USER_ID)


@pytest.mark.parametrize(
    ("method", "url", "service_name"),
    [
        ("POST", PARCEL_SEASONS_URL, "create_parcel_season"),
        ("PUT", SEASON_URL, "update_parcel_season"),
    ],
)
def test_json_null_is_rejected_before_writing(
    client, auth_headers, monkeypatch, method, url, service_name
):
    service = Mock()
    monkeypatch.setattr(parcel_season_routes, service_name, service)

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


@pytest.mark.parametrize(
    ("method", "url", "service_name", "message", "expected_status"),
    [
        (
            "POST", PARCEL_SEASONS_URL, "create_parcel_season",
            "A plan with this name already exists for this crop and season.", 400,
        ),
        (
            "GET", PARCEL_SEASONS_URL, "list_parcel_seasons",
            "Parcel not found: 34", 404,
        ),
        (
            "GET", SEASON_URL, "get_parcel_season_details",
            "Parcel season not found: 57", 404,
        ),
        (
            "PUT", SEASON_URL, "update_parcel_season",
            "Inactive parcels cannot be modified.", 400,
        ),
        (
            "DELETE", SEASON_URL, "delete_parcel_season",
            "This growing season has simulation history and cannot be deleted.", 400,
        ),
    ],
)
def test_service_errors_return_the_endpoint_status_and_original_message(
    client, auth_headers, monkeypatch, management, method, url, service_name, message,
    expected_status,
):
    service = Mock(side_effect=ValueError(message))
    monkeypatch.setattr(parcel_season_routes, service_name, service)

    if method == "POST":
        response = client.post(url, headers=auth_headers, json={**management, "crop": "wheat"})
    elif method == "PUT":
        response = client.put(url, headers=auth_headers, json=management)
    else:
        response = client.open(url, method=method, headers=auth_headers)

    assert response.status_code == expected_status
    assert response.get_json() == {"error": message}
    service.assert_called_once()