from datetime import date

import pytest

from services import crop_season_service


@pytest.mark.parametrize("crop", ["wheat", "barley"])
@pytest.mark.parametrize(
    ("current_date", "expected_start", "expected_end"),
    [
        (date(2026, 8, 31), date(2026, 9, 1), date(2027, 7, 31)),
        (date(2026, 9, 1), date(2027, 9, 1), date(2028, 7, 31)),
        (date(2026, 12, 31), date(2027, 9, 1), date(2028, 7, 31)),
    ],
    ids=["day-before-start", "opening-day", "season-in-progress"],
)
def test_winter_crop_selects_the_next_full_season(
    crop, current_date, expected_start, expected_end
):
    result = crop_season_service.resolve_next_full_season(crop, current_date)

    assert result == {
        "crop": crop,
        "season_start_year": expected_start.year,
        "start_date": expected_start,
        "end_date": expected_end,
    }


@pytest.mark.parametrize(
    ("current_date", "expected_year"),
    [
        (date(2028, 2, 29), 2028),
        (date(2028, 3, 1), 2029),
        (date(2028, 10, 31), 2029),
        (date(2028, 11, 1), 2029),
    ],
    ids=["leap-day-before-start", "opening-day", "last-day", "after-harvest"],
)
def test_maize_season_starts_and_ends_in_the_same_year(current_date, expected_year):
    result = crop_season_service.resolve_next_full_season("maize", current_date)

    assert result == {
        "crop": "maize",
        "season_start_year": expected_year,
        "start_date": date(expected_year, 3, 1),
        "end_date": date(expected_year, 10, 31),
    }


@pytest.mark.parametrize(
    ("crop", "expected_year"),
    [("maize", 2027), ("wheat", 2026), ("barley", 2026)],
)
def test_start_year_depends_on_the_crop_calendar(crop, expected_year):
    result = crop_season_service.resolve_next_season_start_year(crop, date(2026, 4, 1))

    assert result == expected_year


def test_omitting_the_date_uses_today(monkeypatch):
    class FixedDate(date):
        @classmethod
        def today(cls):
            return cls(2026, 9, 1)

    monkeypatch.setattr(crop_season_service, "date", FixedDate)

    result = crop_season_service.resolve_next_full_season("wheat")

    assert result["start_date"] == date(2027, 9, 1)
    assert result["end_date"] == date(2028, 7, 31)


@pytest.mark.parametrize(
    "resolve",
    [
        crop_season_service.resolve_next_full_season,
        crop_season_service.resolve_next_season_start_year,
    ],
)
@pytest.mark.parametrize("crop", ["rye", "", None])
def test_unsupported_crop_is_rejected(resolve, crop):
    with pytest.raises(ValueError, match=r"^Invalid crop\.$"):
        resolve(crop, date(2026, 1, 1))