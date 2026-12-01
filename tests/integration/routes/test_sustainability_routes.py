from unittest.mock import Mock

import pytest
from flask import Flask
from flask_jwt_extended import JWTManager, create_access_token

from routes import sustainability_routes as routes


USER_ID = 7
FARM_ID = 12
SEASON_ID = 57
FARM_URL = f"/api/sustainability/farms/{FARM_ID}/calculate"
SEASON_URL = f"/api/sustainability/parcel-seasons/{SEASON_ID}"


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        JWT_SECRET_KEY="test-only-signing-key-for-sustainability-routes",
    )
    JWTManager(app)
    app.register_blueprint(routes.sustainability_bp)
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
def services(monkeypatch):
    services = Mock()
    monkeypatch.setattr(routes, "calculate_farm_sustainability", services.farm)
    monkeypatch.setattr(routes, "calculate_parcel_season_sustainability", services.season)
    return services


@pytest.mark.parametrize(("method", "url"), [("GET", SEASON_URL), ("POST", FARM_URL)])
def test_requires_authentication_before_calculating(client, services, method, url):
    response = client.open(url, method=method)

    assert response.status_code == 401
    assert services.mock_calls == []


def test_season_returns_the_result_for_the_route_id_and_authenticated_user(
    client, auth_headers, services
):
    result = {
        "calculation_status": "complete",
        "parcel_season_id": SEASON_ID,
        "yield": {
            "source": "current_simulation",
            "simulation_id": 81,
            "expected_yield_t_ha": 5.6,
            "recent_yield_years": None,
        },
        "sustainability": {"sustainability_score": 0.81, "sustainability_score_100": 81},
    }
    services.season.return_value = result

    response = client.get(SEASON_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == result
    services.season.assert_called_once_with(SEASON_ID, USER_ID)


def test_incomplete_season_returns_missing_inputs_as_a_successful_response(
    client, auth_headers, services
):
    result = {
        "calculation_status": "incomplete",
        "parcel_season_id": SEASON_ID,
        "missing_inputs": ["soil_ph", "machine_use"],
        "sustainability": None,
    }
    services.season.return_value = result

    response = client.get(SEASON_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == result
    services.season.assert_called_once_with(SEASON_ID, USER_ID)


def test_farm_calculation_passes_the_selected_seasons_in_request_order(
    client, auth_headers, services
):
    selected = [63, 57]
    result = {
        "farm_id": FARM_ID,
        "calculation_status": "partial",
        "aggregation_method": "official_area_weighted",
        "summary": {
            "selected_season_count": 2,
            "complete_season_count": 1,
            "incomplete_season_count": 1,
            "weighted_area_sum_ha": 4.2,
        },
    }
    services.farm.return_value = result

    response = client.post(
        FARM_URL,
        headers=auth_headers,
        json={"parcel_season_ids": selected},
    )

    assert response.status_code == 200
    assert response.get_json() == result
    services.farm.assert_called_once_with(FARM_ID, USER_ID, [63, 57])


def test_empty_selection_is_forwarded_and_unavailable_scores_remain_null(
    client, auth_headers, services
):
    result = {"farm_id": FARM_ID, "calculation_status": "unavailable", "scores": None}
    services.farm.return_value = result

    response = client.post(FARM_URL, headers=auth_headers, json={"parcel_season_ids": []})

    assert response.status_code == 200
    assert response.get_json() == result
    services.farm.assert_called_once_with(FARM_ID, USER_ID, [])


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("null", "JSON body is required."),
        ("{}", "parcel_season_ids is required."),
    ],
    ids=["null-body", "missing-selection"],
)
def test_farm_rejects_missing_input_before_calling_the_service(
    client, auth_headers, services, body, message
):
    response = client.post(
        FARM_URL,
        headers=auth_headers,
        data=body,
        content_type="application/json",
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": message}
    services.farm.assert_not_called()


def test_invalid_farm_selection_returns_the_service_error(client, auth_headers, services):
    message = "Only one growing season can be selected per parcel."
    services.farm.side_effect = ValueError(message)

    response = client.post(
        FARM_URL,
        headers=auth_headers,
        json={"parcel_season_ids": [57, 58]},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": message}
    services.farm.assert_called_once_with(FARM_ID, USER_ID, [57, 58])


def test_unavailable_season_returns_the_service_error(client, auth_headers, services):
    message = f"Parcel season not found: {SEASON_ID}"
    services.season.side_effect = ValueError(message)

    response = client.get(SEASON_URL, headers=auth_headers)

    assert response.status_code == 400
    assert response.get_json() == {"error": message}
    services.season.assert_called_once_with(SEASON_ID, USER_ID)