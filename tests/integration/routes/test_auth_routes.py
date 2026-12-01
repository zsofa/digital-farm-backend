import pytest
from flask import Flask
from flask_jwt_extended import JWTManager
from unittest.mock import Mock

from routes import auth_routes


AUTH_URL = "/api/auth"


@pytest.fixture
def client():
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        JWT_SECRET_KEY="test-only-signing-key-for-authentication-routes",
    )
    JWTManager(app)
    app.register_blueprint(auth_routes.auth_bp)
    return app.test_client()


@pytest.fixture
def registration():
    return {
        "first_name": "Alex",
        "last_name": "Taylor",
        "email": "alex@example.com",
        "password": "test-password",
    }


@pytest.fixture
def user():
    return {
        "id": 7,
        "first_name": "Alex",
        "last_name": "Taylor",
        "email": "alex@example.com",
        "created_at": "2026-04-01T08:00:00+00:00",
    }


@pytest.mark.parametrize("registered", [True, False], ids=["registered", "available"])
def test_email_availability_returns_the_inverse_of_the_lookup(client, monkeypatch, registered):
    lookup = Mock(return_value=registered)
    monkeypatch.setattr(auth_routes, "email_exists", lookup)

    response = client.post(f"{AUTH_URL}/email-availability", json={"email": "alex@example.com"})

    assert response.status_code == 200
    assert response.get_json() == {"available": not registered}
    lookup.assert_called_once_with("alex@example.com")


@pytest.mark.parametrize(
    "payload",
    [{}, {"email": None}, {"email": "  "}, {"email": 7}, ["alex@example.com"]],
    ids=["missing", "null", "blank", "number", "array"],
)
def test_email_availability_rejects_invalid_input_before_lookup(client, monkeypatch, payload):
    lookup = Mock()
    monkeypatch.setattr(auth_routes, "email_exists", lookup)

    response = client.post(f"{AUTH_URL}/email-availability", json=payload)

    assert response.status_code == 400
    assert response.get_json() == {"error": "Email is required."}
    lookup.assert_not_called()


@pytest.mark.parametrize(
    ("endpoint", "service_name"),
    [("register", "register_user"), ("login", "authenticate_user")],
)
@pytest.mark.parametrize("body", ["null", "[]", "{"], ids=["null", "array", "malformed-json"])
def test_login_and_registration_require_a_json_object(
    client, monkeypatch, endpoint, service_name, body
):
    service = Mock()
    monkeypatch.setattr(auth_routes, service_name, service)

    response = client.post(f"{AUTH_URL}/{endpoint}", data=body, content_type="application/json")

    assert response.status_code == 400
    assert response.get_json() == {"error": "JSON body is required."}
    service.assert_not_called()


def test_registration_returns_the_created_user(client, monkeypatch, registration, user):
    register = Mock(return_value=user)
    monkeypatch.setattr(auth_routes, "register_user", register)

    response = client.post(f"{AUTH_URL}/register", json=registration)

    assert response.status_code == 201
    assert response.get_json() == user
    register.assert_called_once_with(registration)


def test_duplicate_email_returns_conflict_and_the_code_used_by_the_registration_form(
    client, monkeypatch, registration
):
    message = "A user with this email already exists."
    register = Mock(side_effect=auth_routes.EmailAlreadyRegistered(message))
    monkeypatch.setattr(auth_routes, "register_user", register)

    response = client.post(f"{AUTH_URL}/register", json=registration)

    assert response.status_code == 409
    assert response.get_json() == {"error": message, "code": "email_taken"}


def test_registration_returns_the_actual_password_validation_error(client, registration):
    response = client.post(
        f"{AUTH_URL}/register",
        json={**registration, "password": "short"},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Password must contain at least 8 characters."}


def test_login_issues_an_access_token_accepted_by_the_me_endpoint(client, monkeypatch, user):
    authenticate = Mock(return_value=user)
    monkeypatch.setattr(auth_routes, "authenticate_user", authenticate)

    login = client.post(
        f"{AUTH_URL}/login",
        json={"email": user["email"], "password": "test-password"},
    )

    assert login.status_code == 200
    session = login.get_json()
    assert session["user"] == user
    authenticate.assert_called_once_with(user["email"], "test-password")

    profile = client.get(
        f"{AUTH_URL}/me",
        headers={"Authorization": f"Bearer {session['access_token']}"},
    )

    assert profile.status_code == 200
    assert profile.get_json() == {"user_id": user["id"]}


def test_failed_login_returns_unauthorized_without_issuing_a_token(client, monkeypatch):
    message = "Invalid email or password."
    authenticate = Mock(side_effect=ValueError(message))
    monkeypatch.setattr(auth_routes, "authenticate_user", authenticate)

    response = client.post(
        f"{AUTH_URL}/login",
        json={"email": "alex@example.com", "password": "incorrect-password"},
    )

    assert response.status_code == 401
    assert response.get_json() == {"error": message}
    authenticate.assert_called_once_with("alex@example.com", "incorrect-password")


def test_me_requires_a_bearer_token(client):
    response = client.get(f"{AUTH_URL}/me")

    assert response.status_code == 401
    assert "user_id" not in response.get_json()