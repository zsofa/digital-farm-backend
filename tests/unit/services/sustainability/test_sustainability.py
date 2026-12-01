import pytest

from services.sustainability import calculate_sustainability


BASELINE = {
    "crop": "wheat",
    "farming_strategy": "reduced",
    "machine_use": "low",
    "fertilizer_type": "can",
    "fertilizer_quantity_kg_ha": 400.0,
    "soil_ph": 6.5,
    "soil_soc_g_kg": 22.0,
    "soil_clay_pct": 25.0,
    "expected_yield_t_ha": 5.0,
    "yield_source": "current_simulation",
}


@pytest.mark.parametrize(
    ("changes", "expected_score_100"),
    [
        pytest.param({}, 84, id="wheat-reduced-low-machinery"),
        pytest.param(
            {
                "crop": "maize",
                "farming_strategy": "conventional",
                "machine_use": "medium",
                "fertilizer_type": "urea",
                "fertilizer_quantity_kg_ha": 300.0,
                "soil_ph": 5.7,
                "soil_soc_g_kg": 14.0,
                "soil_clay_pct": 40.0,
                "expected_yield_t_ha": 8.0,
            },
            61,
            id="maize-conventional-medium-machinery",
        ),
        pytest.param(
            {
                "crop": "maize",
                "machine_use": "high",
                "fertilizer_type": "urea",
                "soil_ph": 5.0,
                "soil_soc_g_kg": 8.0,
                "soil_clay_pct": 55.0,
                "expected_yield_t_ha": 7.0,
            },
            39,
            id="maize-reduced-high-machinery",
        ),
    ],
)
def test_overall_score_is_the_geometric_mean_of_the_three_component_scores(
    changes, expected_score_100
):
    result = calculate_sustainability(**{**BASELINE, **changes})

    nitrogen_score = result["nitrogen"]["nitrogen_score"]
    soil_score = result["soil"]["soil_health_score"]
    ghg_score = result["ghg"]["ghg_score"]

    for score in (nitrogen_score, soil_score, ghg_score):
        assert 0.0 <= score <= 1.0

    expected_score = (nitrogen_score * soil_score * ghg_score) ** (1 / 3)
    assert result["sustainability_score"] == pytest.approx(expected_score)
    assert result["sustainability_score_100"] == expected_score_100
    assert result["sustainability_score_100"] == round(expected_score * 100)


def test_yield_source_is_preserved_without_changing_scores_for_the_same_yield():
    simulated = calculate_sustainability(**BASELINE)
    regional = calculate_sustainability(**{**BASELINE, "yield_source": "regional_recent_yield"})

    assert simulated["yield_source"] == "current_simulation"
    assert simulated["expected_yield_t_ha"] == 5.0
    assert regional == {**simulated, "yield_source": "regional_recent_yield"}


def test_harvest_removal_can_reduce_the_overall_score_to_zero_without_fertilizer():
    result = calculate_sustainability(**{
        **BASELINE,
        "fertilizer_type": None,
        "fertilizer_quantity_kg_ha": None,
        "expected_yield_t_ha": 8.0,
    })

    nitrogen = result["nitrogen"]
    assert nitrogen["applied_nitrogen_kg_ha"] == 0.0
    assert nitrogen["removed_nitrogen_kg_ha"] == 160.0
    assert nitrogen["nitrogen_balance_kg_ha"] == -160.0
    assert nitrogen["nitrogen_removal_ratio_pct"] is None
    assert nitrogen["nitrogen_score"] == 0.0
    assert result["soil"]["soil_health_score"] > 0.0
    assert result["ghg"]["ghg_score"] > 0.0
    assert result["sustainability_score"] == 0.0
    assert result["sustainability_score_100"] == 0


def test_high_conventional_machinery_preserves_the_score_floor():
    result = calculate_sustainability(**{
        **BASELINE,
        "crop": "maize",
        "farming_strategy": "conventional",
        "machine_use": "high",
        "fertilizer_type": "urea",
        "fertilizer_quantity_kg_ha": 250.0,
        "soil_soc_g_kg": 20.0,
        "expected_yield_t_ha": 7.0,
    })

    assert result["ghg"]["machinery_emission_score"] == pytest.approx(0.10)
    assert result["ghg"]["ghg_score"] > 0.0
    assert result["sustainability_score"] > 0.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"crop": "rye"}, "Unsupported crop: rye"),
        ({"farming_strategy": "precision"}, "Unsupported farming strategy: precision"),
        ({"machine_use": "unknown"}, "Unsupported machine use: unknown"),
        ({"soil_clay_pct": 101.0}, "Clay percentage must be between 0 and 100."),
        ({"expected_yield_t_ha": -1.0}, "Expected yield must be finite and non-negative."),
    ],
)
def test_invalid_inputs_propagate_the_component_validation_error(changes, message):
    with pytest.raises(ValueError) as error:
        calculate_sustainability(**{**BASELINE, **changes})

    assert str(error.value) == message