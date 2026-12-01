import sys
from datetime import date
from unittest.mock import Mock

import pytest

from ml.scenarios import weather_scenarios as weather


class FixedDate(date):
    @classmethod
    def today(cls):
        return cls(2025, 3, 1)


@pytest.mark.parametrize(
    ("crop", "extra_args", "expected_year"),
    [
        ("maize", [], 2026),
        ("wheat", [], 2025),
        ("maize", ["--target-year", "2030"], 2030),
    ],
)
def test_cli_generates_and_prints_weather_scenarios(
    monkeypatch, capsys, crop, extra_args, expected_year
):
    history = [
        {"year": year, "temperature": 12.5, "precipitation": 100 + 10 * index}
        for index, year in enumerate(range(2010, 2025))
    ]
    load_history = Mock(return_value=history)
    monkeypatch.setattr(weather, "load_weather_history", load_history)
    monkeypatch.setattr(weather, "date", FixedDate)
    monkeypatch.setattr(
        sys, "argv", ["weather_scenarios", "--county", "Vas", "--crop", crop, *extra_args]
    )

    weather.main()

    load_history.assert_called_once_with("Vas", crop, expected_year)
    output = capsys.readouterr().out
    assert "County: Vas" in output
    assert f"Crop: {crop}" in output
    assert f"Target season start year: {expected_year}" in output

    for scenario, precipitation in [
        ("DRY_HOT", "168.00"),
        ("EXPECTED", "195.00"),
        ("WET_COOL", "222.00"),
    ]:
        assert (
            f"{scenario}\nTemperature: 12.500 °C\nPrecipitation: {precipitation} mm"
            in output
        )


@pytest.mark.parametrize(
    ("arguments", "invalid_argument"),
    [
        (["--crop", "wheat"], "--county"),
        (["--county", "Vas"], "--crop"),
        (["--county", "Vas", "--crop", "rice"], "rice"),
        (["--county", "Vas", "--crop", "maize", "--target-year", "next"], "next"),
    ],
)
def test_cli_rejects_invalid_arguments_before_loading_history(
    monkeypatch, capsys, arguments, invalid_argument
):
    load_history = Mock()
    monkeypatch.setattr(weather, "load_weather_history", load_history)
    monkeypatch.setattr(sys, "argv", ["weather_scenarios", *arguments])

    with pytest.raises(SystemExit) as error:
        weather.main()

    assert error.value.code == 2
    assert invalid_argument in capsys.readouterr().err
    load_history.assert_not_called()