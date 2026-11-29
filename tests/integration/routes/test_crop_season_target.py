from datetime import date

import pytest
from flask import Flask
from flask_jwt_extended import JWTManager, create_access_token

from routes.parcel_season_routes import parcel_season_bp
from services import crop_season_service


ENDPOINT = "/api/crop-seasons/next"


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        JWT_SECRET_KEY="test-only-signing-key-for-crop-season-routes",
    )
    JWTManager(app)
    app.register_blueprint(parcel_season_bp)
    return app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def auth_headers(app):
    with app.app_context():
        token = create_access_token(identity="7")
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize(
    ("requested_crop", "expected_crop", "start_year", "start_date", "end_date"),
    [
        ("maize", "maize", 2027, "2027-03-01", "2027-10-31"),
        ("WHEAT", "wheat", 2026, "2026-09-01", "2027-07-31"),
        ("BaRlEy", "barley", 2026, "2026-09-01", "2027-07-31"),
    ],
)
def test_returns_next_full_season_as_json(
    client, auth_headers, monkeypatch,
    requested_crop, expected_crop, start_year, start_date, end_date,
):
    class FixedDate(date):
        @classmethod
        def today(cls):
            return cls(2026, 3, 1)

    monkeypatch.setattr(crop_season_service, "date", FixedDate)

    response = client.get(
        ENDPOINT,
        query_string={"crop": requested_crop},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.is_json
    assert response.get_json() == {
        "crop": expected_crop,
        "season_start_year": start_year,
        "start_date": start_date,
        "end_date": end_date,
    }


@pytest.mark.parametrize(
    "query",
    [{}, {"crop": ""}, {"crop": "rye"}],
    ids=["missing-crop", "empty-crop", "unsupported-crop"],
)
def test_invalid_crop_returns_bad_request(client, auth_headers, query):
    response = client.get(ENDPOINT, query_string=query, headers=auth_headers)

    assert response.status_code == 400
    assert response.get_json() == {"error": "Invalid crop."}


def test_requires_authentication(client):
    response = client.get(ENDPOINT, query_string={"crop": "wheat"})

    assert response.status_code == 401