import math

import pytest

from services.sustainability import ghg_calculator as ghg


@pytest.mark.parametrize(
    ("fertilizer", "expected_emission"),
    [("AN", 429.0), ("can", 429.0), ("Urea", 588.0)],
)
def test_fertilizer_emissions_use_the_factor_for_each_fertilizer(fertilizer, expected_emission):
    result = ghg.calculate_fertilizer_emission(fertilizer, applied_nitrogen_kg_ha=100.0)

    assert result == pytest.approx(expected_emission)


def test_zero_applied_nitrogen_requires_no_fertilizer_type():
    assert ghg.calculate_fertilizer_emission(None, 0.0) == 0.0


@pytest.mark.parametrize(
    ("fertilizer", "message"),
    [
        (None, "Fertilizer type is required when applied nitrogen is greater than zero."),
        ("unknown", "Unsupported fertilizer type: unknown"),
    ],
)
def test_positive_applied_nitrogen_requires_a_supported_fertilizer(fertilizer, message):
    with pytest.raises(ValueError) as error:
        ghg.calculate_fertilizer_emission(fertilizer, 100.0)

    assert str(error.value) == message


@pytest.mark.parametrize(
    ("emission", "expected_score"),
    [(0.0, 1.0), (441.0, 0.75), (882.0, 0.5), (1764.0, 0.0), (2000.0, 0.0)],
)
def test_fertilizer_score_decreases_to_zero_at_the_emission_limit(emission, expected_score):
    assert ghg.calculate_fertilizer_emission_score(emission) == pytest.approx(expected_score)


@pytest.mark.parametrize(
    ("machine_use", "strategy", "expected_score", "expected_emission"),
    [
        ("low", "conventional", 0.75, 0.25),
        ("medium", "Conventional", 0.40, 0.60),
        ("HIGH", "conventional", 0.10, 1.00),
        ("Low", "reduced", 0.825, 0.175),
        ("medium", "REDUCED", 0.58, 0.42),
        ("high", "reduced", 0.30, 0.70),
    ],
)
def test_machinery_score_and_relative_emission_for_each_management_option(
    machine_use, strategy, expected_score, expected_emission
):
    score, emission = ghg.calculate_machinery_emission_score(machine_use, strategy)

    assert score == pytest.approx(expected_score)
    assert emission == pytest.approx(expected_emission)


@pytest.mark.parametrize(
    ("machine_use", "strategy", "message"),
    [
        ("unknown", "reduced", "Unsupported machine use: unknown"),
        ("medium", "precision", "Unsupported farming strategy: precision"),
    ],
)
def test_invalid_management_options_identify_the_unsupported_value(machine_use, strategy, message):
    with pytest.raises(ValueError) as error:
        ghg.calculate_machinery_emission_score(machine_use, strategy)

    assert str(error.value) == message


def test_ghg_metrics_convert_fertilizer_mass_to_nitrogen_before_calculating_emissions():
    result = ghg.calculate_ghg_metrics(
        fertilizer_type="CAN",
        fertilizer_quantity_kg_ha=250.0,
        machine_use="medium",
        farming_strategy="reduced",
    )

    expected_emission = 65.0 * 4.29
    expected_fertilizer_score = 1.0 - expected_emission / 1764.0

    assert result == pytest.approx({
        "fertilizer_emission_kg_co2e_ha": expected_emission,
        "fertilizer_emission_score": expected_fertilizer_score,
        "machinery_relative_emission": 0.42,
        "machinery_emission_score": 0.58,
        "ghg_score": math.sqrt(expected_fertilizer_score * 0.58),
    })


def test_without_fertilizer_the_combined_score_still_reflects_machinery_use():
    result = ghg.calculate_ghg_metrics(None, None, "high", "conventional")

    assert result == pytest.approx({
        "fertilizer_emission_kg_co2e_ha": 0.0,
        "fertilizer_emission_score": 1.0,
        "machinery_relative_emission": 1.0,
        "machinery_emission_score": 0.10,
        "ghg_score": math.sqrt(0.10),
    })


def test_emissions_above_the_limit_give_a_zero_combined_score():
    result = ghg.calculate_ghg_metrics("urea", 1000.0, "low", "reduced")

    assert result["fertilizer_emission_kg_co2e_ha"] == pytest.approx(2704.8)
    assert result["fertilizer_emission_score"] == 0.0
    assert result["machinery_emission_score"] == pytest.approx(0.825)
    assert result["ghg_score"] == 0.0


@pytest.mark.parametrize("quantity", [-1.0, math.nan, math.inf, -math.inf])
def test_ghg_metrics_reject_invalid_fertilizer_quantities(quantity):
    with pytest.raises(ValueError, match=r"^Fertilizer quantity must be finite and non-negative\.$"):
        ghg.calculate_ghg_metrics("CAN", quantity, "low", "reduced")