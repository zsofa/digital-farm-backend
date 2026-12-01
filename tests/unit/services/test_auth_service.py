from datetime import datetime, timezone
from unittest.mock import MagicMock, Mock

import pytest
from werkzeug.security import check_password_hash, generate_password_hash

from services import auth_service as service


CREATED_AT = datetime(2026, 4, 1, 8, 0, tzinfo=timezone.utc)
EMAIL = "alex@example.com"
PASSWORD = " test password "


@pytest.fixture
def registration():
    return {
        "first_name": "  Alex ",
        "last_name": " Taylor  ",
        "email": "  Alex@Example.COM ",
        "password": PASSWORD,
    }


@pytest.fixture
def public_user():
    return {
        "id": 7,
        "first_name": "Alex",
        "last_name": "Taylor",
        "email": EMAIL,
        "created_at": CREATED_AT.isoformat(),
    }


@pytest.fixture
def cursor(monkeypatch):
    connection = MagicMock()
    connection.__enter__.return_value = connection
    monkeypatch.setattr(service, "get_connection", lambda: connection)
    return connection.cursor.return_value.__enter__.return_value


@pytest.fixture(scope="module")
def stored_hash():
    return generate_password_hash(PASSWORD)


@pytest.mark.parametrize("exists", [True, False], ids=["registered", "available"])
def test_email_lookup_normalizes_the_address(cursor, exists):
    cursor.fetchone.return_value = (exists,)

    assert service.email_exists("  Alex@Example.COM ") is exists

    assert cursor.execute.call_args.args[1] == (EMAIL,)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("first_name", "   ", "First name is required."),
        ("last_name", "", "Last name is required."),
        ("email", "  ", "Email is required."),
        ("password", "1234567", "Password must contain at least 8 characters."),
    ],
)
def test_invalid_registration_stops_before_hashing_or_opening_a_connection(
    monkeypatch, registration, field, value, message
):
    hash_password = Mock()
    connect = Mock()
    monkeypatch.setattr(service, "generate_password_hash", hash_password)
    monkeypatch.setattr(service, "get_connection", connect)

    with pytest.raises(ValueError) as error:
        service.register_user({**registration, field: value})

    assert str(error.value) == message
    hash_password.assert_not_called()
    connect.assert_not_called()


@pytest.mark.parametrize("password", ["12345678", PASSWORD], ids=["minimum-length", "with-spaces"])
def test_registration_normalizes_user_details_and_hashes_the_exact_password(
    cursor, registration, public_user, password
):
    cursor.fetchone.return_value = (7, "Alex", "Taylor", EMAIL, CREATED_AT)

    result = service.register_user({**registration, "password": password})

    first_name, last_name, email, password_hash = cursor.execute.call_args.args[1]
    assert (first_name, last_name, email) == ("Alex", "Taylor", EMAIL)
    assert password_hash != password
    assert check_password_hash(password_hash, password)
    assert result == public_user


def test_registration_raises_a_distinct_error_when_the_email_already_exists(cursor, registration):
    cursor.fetchone.return_value = None

    with pytest.raises(service.EmailAlreadyRegistered) as error:
        service.register_user(registration)

    assert str(error.value) == "A user with this email already exists."


def test_login_accepts_a_normalized_email_and_returns_only_public_fields(
    cursor, stored_hash, public_user
):
    cursor.fetchone.return_value = (7, "Alex", "Taylor", EMAIL, stored_hash, CREATED_AT)

    result = service.authenticate_user("  ALEX@Example.com ", PASSWORD)

    assert cursor.execute.call_args.args[1] == (EMAIL,)
    assert result == public_user


@pytest.mark.parametrize(
    ("account_exists", "password"),
    [(False, PASSWORD), (True, "incorrect-password"), (True, PASSWORD.strip())],
    ids=["unknown-email", "wrong-password", "password-whitespace-changed"],
)
def test_login_returns_the_same_error_for_unknown_accounts_and_incorrect_passwords(
    cursor, stored_hash, account_exists, password
):
    cursor.fetchone.return_value = (
        (7, "Alex", "Taylor", EMAIL, stored_hash, CREATED_AT) if account_exists else None
    )

    with pytest.raises(ValueError) as error:
        service.authenticate_user(EMAIL, password)

    assert str(error.value) == "Invalid email or password."