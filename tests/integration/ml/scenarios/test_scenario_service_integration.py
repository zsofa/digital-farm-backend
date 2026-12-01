import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from ml.scenarios import scenario_service, weather_scenarios
from ml.scenarios.features import SCENARIO_FEATURE_COLUMNS


@pytest.fixture
def model_file(tmp_path, monkeypatch):
    feature_columns = [name for name in SCENARIO_FEATURE_COLUMNS if name != "crop"]
    training_data = pd.DataFrame(
        [
            [6.5, 20.0, 30.0, 12.0, 100.0, 5.0],
            [6.5, 20.0, 30.0, 12.0, 200.0, 5.0],
        ],
        columns=[
            "soil_ph",
            "soil_soc_g_kg",
            "soil_clay_pct",
            "season_temperature_c",
            "season_precipitation_mm",
            "recent_yield_mean_t_ha",
        ],
    )

    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(
        ColumnTransformer([("numeric", "passthrough", feature_columns)]),
        LinearRegression(),
    )
    model.fit(training_data.assign(crop="maize")[SCENARIO_FEATURE_COLUMNS], [3.0, 5.0])

    path = tmp_path / "scenario_model.joblib"
    joblib.dump(
        {
            "model": model,
            "model_type": "linear_regression",
            "model_variant": "precipitation",
            "version": "v1",
        },
        path,
    )
    monkeypatch.setattr(scenario_service, "MODEL_FILE", path)
    monkeypatch.setattr(scenario_service, "_model_artifact", None)


@pytest.mark.parametrize("area_ha", [None, 0.0, 2.5])
def test_weather_history_drives_yield_and_total_production(monkeypatch, model_file, area_ha):
    history = [
        {"year": 2010 + index, "temperature": 12.0, "precipitation": 50 + 10 * index}
        for index in range(15)
    ]
    soil = {"soil_ph": 6.5, "soil_soc_g_kg": 20.0, "soil_clay_pct": 30.0}
    yield_years = [2020, 2021, 2022, 2023, 2024]

    def load_history(county_name, crop, target_year):
        assert (county_name, crop, target_year) == ("Vas", "maize", 2025)
        return history

    def load_recent_yield(county_name, crop, target_year):
        assert (county_name, crop, target_year) == ("Vas", "maize", 2025)
        return 5.0, yield_years

    monkeypatch.setattr(weather_scenarios, "load_weather_history", load_history)
    monkeypatch.setattr(scenario_service, "calculate_recent_yield", load_recent_yield)

    result = scenario_service.simulate_yield_scenarios(
        county_name="Vas",
        crop="maize",
        target_season_start_year=2025,
        soil=soil,
        area_ha=area_ha,
    )

    expected_scenarios = {}
    for name, rainfall, predicted_yield in [
        ("dry_hot", 118.0, 3.36),
        ("expected", 145.0, 3.90),
        ("wet_cool", 172.0, 4.44),
    ]:
        scenario = {
            "temperature_c": 12.0,
            "precipitation_mm": rainfall,
            "predicted_yield_t_ha": predicted_yield,
        }
        if area_ha is not None:
            scenario["estimated_total_t"] = round(predicted_yield * area_ha, 3)
        expected_scenarios[name] = scenario

    assert result == {
        "county_name": "Vas",
        "crop": "maize",
        "target_season_start_year": 2025,
        "recent_yield_mean_t_ha": 5.0,
        "recent_yield_years": yield_years,
        "soil": soil,
        "scenarios": expected_scenarios,
        "model_type": "linear_regression",
        "model_version": "precipitation/v1",
    }