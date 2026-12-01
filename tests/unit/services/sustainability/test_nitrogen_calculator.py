import math

import pytest

from services.sustainability import nitrogen_calculator as nitrogen


@pytest.mark.parametrize(
    ("fertilizer", "expected_nitrogen"),
    [("AN", 34.0), ("Urea", 46.0), ("can", 26.0)],
)
def test_applied_nitrogen_uses_the_fertilizer_specific_fraction(fertilizer, expected_nitrogen):
    assert nitrogen.calculate_applied_nitrogen(fertilizer, 100.0) == pytest.approx(
        expected_nitrogen
    )


@pytest.mark.parametrize(
    ("fertilizer", "quantity"),
    [(None, None), (None, 0.0), ("CAN", None), ("AN", 0.0)],
)
def test_missing_or_zero_quantity_gives_zero_applied_nitrogen(fertilizer, quantity):
    assert nitrogen.calculate_applied_nitrogen(fertilizer, quantity) == 0.0


@pytest.mark.parametrize("quantity", [-0.01, math.nan, math.inf, -math.inf])
def test_invalid_fertilizer_quantity_is_rejected(quantity):
    with pytest.raises(ValueError, match=r"^Fertilizer quantity must be finite and non-negative\.$"):
        nitrogen.calculate_applied_nitrogen("CAN", quantity)


@pytest.mark.parametrize("fertilizer", [None, ""])
def test_positive_quantity_requires_a_fertilizer_type(fertilizer):
    with pytest.raises(ValueError, match="Fertilizer type is required"):
        nitrogen.calculate_applied_nitrogen(fertilizer, 100.0)


def test_unknown_fertilizer_is_rejected_for_a_positive_quantity():
    with pytest.raises(ValueError, match=r"^Unsupported fertilizer type: unknown$"):
        nitrogen.calculate_applied_nitrogen("unknown", 100.0)


@pytest.mark.parametrize(
    ("crop", "expected_removal"),
    [("Wheat", 100.0), ("BARLEY", 90.0), ("maize", 80.0)],
)
def test_grain_nitrogen_removal_uses_crop_and_yield(crop, expected_removal):
    assert nitrogen.calculate_nitrogen_removed(5.0, crop) == pytest.approx(expected_removal)


@pytest.mark.parametrize("yield_t_ha", [-0.01, math.nan, math.inf, -math.inf])
def test_invalid_yield_is_rejected(yield_t_ha):
    with pytest.raises(ValueError, match=r"^Expected yield must be finite and non-negative\.$"):
        nitrogen.calculate_nitrogen_removed(yield_t_ha, "wheat")


def test_unknown_crop_is_rejected_even_when_yield_is_zero():
    with pytest.raises(ValueError, match=r"^Unsupported crop: rye$"):
        nitrogen.calculate_nitrogen_removed(0.0, "rye")


@pytest.mark.parametrize(
    ("applied", "expected_score"),
    [(0.0, 1.0), (75.0, 0.75), (150.0, 0.5), (300.0, 0.0), (450.0, 0.0)],
)
def test_input_score_reaches_zero_at_the_input_limit(applied, expected_score):
    assert nitrogen.calculate_nitrogen_input_score(applied) == pytest.approx(expected_score)


@pytest.mark.parametrize(
    ("balance", "expected_score"),
    [
        (-200.0, 0.0),
        (-150.0, 0.0),
        (-75.0, 0.5),
        (0.0, 1.0),
        (50.0, 0.5),
        (100.0, 0.0),
        (150.0, 0.0),
    ],
)
def test_balance_score_uses_separate_deficit_and_surplus_limits(balance, expected_score):
    assert nitrogen.calculate_nitrogen_balance_score(balance) == pytest.approx(expected_score)


def test_metrics_report_a_deficit_and_allow_a_removal_ratio_above_one_hundred_percent():
    result = nitrogen.calculate_nitrogen_metrics(
        fertilizer_type="CAN",
        fertilizer_quantity_kg_ha=250.0,
        crop="wheat",
        expected_yield_t_ha=5.0,
    )

    assert result == pytest.approx({
        "applied_nitrogen_kg_ha": 65.0,
        "removed_nitrogen_kg_ha": 100.0,
        "nitrogen_balance_kg_ha": -35.0,
        "nitrogen_removal_ratio_pct": 100.0 / 65.0 * 100.0,
        "nitrogen_input_score": 1.0 - 65.0 / 300.0,
        "nitrogen_balance_score": 1.0 - 35.0 / 150.0,
        "nitrogen_score": math.sqrt((1.0 - 65.0 / 300.0) * (1.0 - 35.0 / 150.0)),
    })


def test_zero_fertilizer_input_leaves_the_ratio_undefined_and_preserves_grain_removal():
    result = nitrogen.calculate_nitrogen_metrics(None, None, "barley", 5.0)

    assert result["applied_nitrogen_kg_ha"] == 0.0
    assert result["removed_nitrogen_kg_ha"] == 90.0
    assert result["nitrogen_balance_kg_ha"] == -90.0
    assert result["nitrogen_removal_ratio_pct"] is None
    assert result["nitrogen_score"] == pytest.approx(math.sqrt(0.4))


def test_zero_yield_with_positive_input_gives_zero_removal_ratio_and_a_surplus():
    result = nitrogen.calculate_nitrogen_metrics("urea", 100.0, "maize", 0.0)

    assert result["removed_nitrogen_kg_ha"] == 0.0
    assert result["nitrogen_removal_ratio_pct"] == 0.0
    assert result["nitrogen_balance_kg_ha"] == pytest.approx(46.0)
    assert result["nitrogen_balance_score"] == pytest.approx(0.54)