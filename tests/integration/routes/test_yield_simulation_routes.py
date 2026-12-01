from unittest.mock import Mock, call

import pytest
from flask import Flask
from flask_jwt_extended import JWTManager, create_access_token

from routes import yield_simulation_routes as routes


USER_ID = 7
SEASON_ID = 57
SIMULATION_ID = 81
SEASON_URL = f"/api/yield-simulations/parcel-seasons/{SEASON_ID}"
SIMULATION_URL = f"/api/yield-simulations/{SIMULATION_ID}"


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        JWT_SECRET_KEY="test-only-signing-key-for-yield-simulation-routes",
    )
    JWTManager(app)
    app.register_blueprint(routes.yield_simulation_bp)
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
    monkeypatch.setattr(routes, "ensure_parcel_season_owned_by_user", services.check_season)
    monkeypatch.setattr(routes, "ensure_simulation_owned_by_user", services.check_simulation)
    monkeypatch.setattr(routes, "create_yield_simulation", services.create)
    monkeypatch.setattr(routes, "get_simulation", services.read)
    monkeypatch.setattr(routes, "list_simulations_for_parcel_season", services.list_history)
    return services


@pytest.mark.parametrize(
    ("method", "url"),
    [("POST", SEASON_URL), ("GET", SEASON_URL), ("GET", SIMULATION_URL)],
    ids=["create", "list", "read"],
)
def test_requires_authentication_before_accessing_simulations(client, services, method, url):
    response = client.open(url, method=method)

    assert response.status_code == 401
    assert services.mock_calls == []


def test_create_checks_season_ownership_and_returns_the_new_simulation_id(
    client, auth_headers, services
):
    services.create.return_value = {"simulation_id": SIMULATION_ID}

    response = client.post(SEASON_URL, headers=auth_headers, json={})

    assert response.status_code == 201
    assert response.get_json() == {"simulation_id": SIMULATION_ID}
    assert services.mock_calls == [
        call.check_season(SEASON_ID, USER_ID),
        call.create(SEASON_ID),
    ]


def test_read_checks_simulation_ownership_and_returns_the_stored_results(
    client, auth_headers, services
):
    details = {
        "simulation_id": SIMULATION_ID,
        "simulation_number": 2,
        "parcel_season_id": SEASON_ID,
        "parcel_revision_at_run": 2,
        "current_parcel_revision": 3,
        "status": "outdated",
        "scenarios": {
            "expected": {"predicted_yield_t_ha": 5.6, "estimated_total_t": 28.0},
        },
    }
    services.read.return_value = details

    response = client.get(SIMULATION_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == details
    assert services.mock_calls == [
        call.check_simulation(SIMULATION_ID, USER_ID),
        call.read(SIMULATION_ID),
    ]


@pytest.mark.parametrize(
    "history",
    [
        [],
        [
            {"simulation_id": 93, "simulation_number": 2, "status": "current"},
            {"simulation_id": 81, "simulation_number": 1, "status": "outdated"},
        ],
    ],
    ids=["no-simulations", "multiple-simulations"],
)
def test_list_returns_the_history_for_the_requested_season(
    client, auth_headers, services, history
):
    services.list_history.return_value = history

    response = client.get(SEASON_URL, headers=auth_headers)

    assert response.status_code == 200
    assert response.get_json() == history
    assert services.mock_calls == [
        call.check_season(SEASON_ID, USER_ID),
        call.list_history(SEASON_ID),
    ]


@pytest.mark.parametrize(
    ("method", "url", "check_name", "resource_id", "message", "expected_status"),
    [
        ("POST", SEASON_URL, "check_season", SEASON_ID, "Parcel season not found: 57", 400),
        ("GET", SEASON_URL, "check_season", SEASON_ID, "Parcel season not found: 57", 404),
        ("GET", SIMULATION_URL, "check_simulation", SIMULATION_ID, "Simulation not found: 81", 404),
    ],
    ids=["cannot-create", "cannot-list", "cannot-read"],
)
def test_failed_ownership_check_stops_the_request(
    client, auth_headers, services, method, url, check_name, resource_id, message, expected_status
):
    check = getattr(services, check_name)
    check.side_effect = ValueError(message)

    response = client.open(url, method=method, headers=auth_headers)

    assert response.status_code == expected_status
    assert response.get_json() == {"error": message}
    check.assert_called_once_with(resource_id, USER_ID)
    services.create.assert_not_called()
    services.read.assert_not_called()
    services.list_history.assert_not_called()


def test_create_returns_a_bad_request_when_the_parcel_is_inactive(client, auth_headers, services):
    message = "Yield simulations cannot be created for an inactive parcel."
    services.create.side_effect = ValueError(message)

    response = client.post(SEASON_URL, headers=auth_headers, json={})

    assert response.status_code == 400
    assert response.get_json() == {"error": message}
    assert services.mock_calls == [
        call.check_season(SEASON_ID, USER_ID),
        call.create(SEASON_ID),
    ]


def test_read_returns_not_found_if_the_simulation_disappears_after_the_ownership_check(
    client, auth_headers, services
):
    message = f"Yield simulation not found: {SIMULATION_ID}"
    services.read.side_effect = ValueError(message)

    response = client.get(SIMULATION_URL, headers=auth_headers)

    assert response.status_code == 404
    assert response.get_json() == {"error": message}
    assert services.mock_calls == [
        call.check_simulation(SIMULATION_ID, USER_ID),
        call.read(SIMULATION_ID),
    ]