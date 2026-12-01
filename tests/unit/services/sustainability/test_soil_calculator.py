import pytest

from services.sustainability import soil_calculator as soil


@pytest.mark.parametrize(
    ("ph", "expected"),
    [
        (4.0, 0.0),
        (4.5, 0.0),
        (5.25, 0.5),
        (6.0, 1.0),
        (6.5, 1.0),
        (7.0, 1.0),
        (7.75, 0.5),
        (8.5, 0.0),
        (9.0, 0.0),
    ],
)
def test_ph_score_peaks_between_six_and_seven_and_declines_on_both_sides(ph, expected):
    assert soil.calculate_ph_score(ph) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("soc_g_kg", "expected"),
    [(0.0, 0.0), (5.0, 0.25), (10.0, 0.5), (20.0, 1.0), (40.0, 1.0)],
)
def test_organic_carbon_score_reaches_its_maximum_at_twenty_grams_per_kilogram(
    soc_g_kg, expected
):
    assert soil.calculate_soc_score(soc_g_kg) == pytest.approx(expected)


def test_negative_organic_carbon_is_rejected():
    with pytest.raises(ValueError, match=r"^SOC cannot be negative\.$"):
        soil.calculate_soc_score(-0.01)


@pytest.mark.parametrize(
    ("clay_pct", "expected"),
    [
        (0.0, 0.6),
        (5.0, 0.6),
        (10.0, 0.8),
        (15.0, 1.0),
        (25.0, 1.0),
        (35.0, 1.0),
        (42.5, 0.8),
        (50.0, 0.6),
        (100.0, 0.6),
    ],
)
def test_clay_score_interpolates_between_the_floor_and_the_optimal_range(clay_pct, expected):
    assert soil.calculate_clay_score(clay_pct) == pytest.approx(expected)


@pytest.mark.parametrize("clay_pct", [-0.01, 100.01, float("nan")])
def test_invalid_clay_percentage_is_rejected(clay_pct):
    with pytest.raises(ValueError, match=r"^Clay percentage must be between 0 and 100\.$"):
        soil.calculate_clay_score(clay_pct)


@pytest.mark.parametrize(
    ("strategy", "crop", "expected"),
    [
        ("Conventional", "WHEAT", 0.5875),
        ("conventional", "barley", 0.5875),
        ("conventional", "maize", 0.55),
        ("Reduced", "wheat", 0.8875),
        ("reduced", "BARLEY", 0.8875),
        ("reduced", "Maize", 0.85),
    ],
)
def test_management_score_for_each_supported_strategy_and_crop(strategy, crop, expected):
    score, _ = soil.calculate_soil_management_score(strategy, crop)

    assert score == pytest.approx(expected)


@pytest.mark.parametrize(
    ("strategy", "crop", "message"),
    [
        ("precision", "wheat", "Unsupported farming strategy: precision"),
        ("reduced", "rye", "Unsupported crop: rye"),
    ],
)
def test_unsupported_management_inputs_identify_the_invalid_value(strategy, crop, message):
    with pytest.raises(ValueError) as error:
        soil.calculate_soil_management_score(strategy, crop)

    assert str(error.value) == message


def test_soil_metrics_return_the_component_scores_and_weighted_health_score():
    result = soil.calculate_soil_metrics(
        ph=5.25,
        soc_g_kg=8.0,
        clay_pct=10.0,
        farming_strategy="reduced",
        crop="maize",
    )

    assert result == pytest.approx({
        "ph_score": 0.5,
        "soc_score": 0.4,
        "clay_score": 0.8,
        "strategy_score": 0.9,
        "crop_impact_score": 0.7,
        "soil_condition_score": 0.495,
        "soil_management_score": 0.85,
        "soil_health_score": 0.6015,
    })