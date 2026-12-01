from unittest.mock import Mock, call

import pytest
from flask import Flask
from flask_jwt_extended import JWTManager, create_access_token

from routes import parcel_soil_routes


USER_ID = 7
PARCEL_ID = 34
SOIL_URL = f"/api/parcels/{PARCEL_ID}/soil"

MEASUREMENT = {
    "soil_ph": 6.8,
    "soil_soc_g_kg": 20.0,
    "soil_clay_pct": 30.0,
    "measured_at": "2026-04-01",
}

REFERENCE = {
    "source": "soilgrids",
    "soil_ph": 7.0,
    "soil_soc_g_kg": 19.0,
    "soil_clay_pct": 28.0,
    "measured_at": None,
}


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        JWT_SECRET_KEY="test-only-signing-key-for-parcel-soil-routes",
    )
    JWTManager(app)
    app.register_blueprint(parcel_soil_routes.parcel_soil_bp)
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
def soil_services(monkeypatch):
    services = Mock()
    monkeypatch.setattr(parcel_soil_routes, "ensure_parcel_owned_by_user", services.check_owner)
    monkeypatch.setattr(parcel_soil_routes, "resolve_parcel_soil", services.resolve)
    monkeypatch.setattr(parcel_soil_routes, "save_user_soil", services.save)
    monkeypatch.setattr(parcel_soil_routes, "delete_user_soil", services.delete)
    return services


@pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
def test_authentication_is_required_before_any_soil_operation(client, soil_services, method):
    response = client.open(SOIL_URL, method=method, json=MEASUREMENT)

    assert response.status_code == 401
    assert soil_services.mock_calls == []


@pytest.mark.parametrize(
    ("method", "expected_status"),
    [("GET", 404), ("POST", 400), ("DELETE", 404)],
)
def test_failed_ownership_check_stops_the_operation(
    client, auth_headers, soil_services, method, expected_status
):
    soil_services.check_owner.side_effect = ValueError("Parcel not found: 34")

    response = client.open(SOIL_URL, method=method, headers=auth_headers, json=MEASUREMENT)

    assert response.status_code == expected_status
    assert response.get_json() == {"error": "Parcel not found: 34"}
    assert soil_services.mock_calls == [call.check_owner(PARCEL_ID, USER_ID)]


@pytest.mark.parametrize(
    "soil",
    [{**MEASUREMENT, "source": "user"}, REFERENCE, None],
    ids=["user-measurement", "soilgrids-reference", "unavailable"],
)
def test_get_returns_the_active_soil_or_json_null(client, auth_headers, soil_services, soil):
    soil_services.resolve.return_value = soil

    response = client.get(SOIL_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.is_json
    assert response.get_json() == soil
    assert soil_services.mock_calls == [
        call.check_owner(PARCEL_ID, USER_ID),
        call.resolve(PARCEL_ID),
    ]


def test_post_returns_the_saved_user_measurement(client, auth_headers, soil_services):
    saved = {
        **MEASUREMENT,
        "id": 91,
        "parcel_id": PARCEL_ID,
        "source": "user",
        "created_at": "2026-04-02T08:00:00+00:00",
    }
    soil_services.save.return_value = saved

    response = client.post(SOIL_URL, headers=auth_headers, json=MEASUREMENT)

    assert response.status_code == 200
    assert response.get_json() == saved
    assert soil_services.mock_calls == [
        call.check_owner(PARCEL_ID, USER_ID),
        call.save(PARCEL_ID, MEASUREMENT),
    ]


def test_post_rejects_json_null_before_saving(client, auth_headers, soil_services):
    response = client.post(
        SOIL_URL,
        headers=auth_headers,
        data="null",
        content_type="application/json",
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "JSON body is required."}
    assert soil_services.mock_calls == [call.check_owner(PARCEL_ID, USER_ID)]


def test_post_returns_the_real_validation_error_for_out_of_range_ph(
    client, auth_headers, monkeypatch
):
    check_owner = Mock()
    monkeypatch.setattr(parcel_soil_routes, "ensure_parcel_owned_by_user", check_owner)

    response = client.post(
        SOIL_URL,
        headers=auth_headers,
        json={**MEASUREMENT, "soil_ph": 14.1},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Soil pH must be between 0 and 14."}
    check_owner.assert_called_once_with(PARCEL_ID, USER_ID)


@pytest.mark.parametrize(
    ("deleted", "remaining_soil"),
    [(True, REFERENCE), (True, None), (False, REFERENCE)],
    ids=["reference-restored", "no-reference-available", "no-user-measurement-to-remove"],
)
def test_delete_resolves_the_remaining_soil_after_removal(
    client, auth_headers, soil_services, deleted, remaining_soil
):
    soil_services.delete.return_value = deleted
    soil_services.resolve.return_value = remaining_soil

    response = client.delete(SOIL_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.is_json
    assert response.get_json() == remaining_soil
    assert soil_services.mock_calls == [
        call.check_owner(PARCEL_ID, USER_ID),
        call.delete(PARCEL_ID),
        call.resolve(PARCEL_ID),
    ]