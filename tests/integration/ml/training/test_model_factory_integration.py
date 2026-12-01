import joblib
import numpy as np
import pandas as pd
import pytest

from ml.scenarios.features import SCENARIO_FEATURE_COLUMNS
from ml.training.model_factory import create_model


@pytest.fixture
def training_data():
    rows = []
    yields = []

    for rainfall in (150.0, 200.0, 250.0, 300.0):
        for crop in ("wheat", "barley"):
            rows.append(
                {
                    "crop": crop,
                    "soil_ph": 6.5,
                    "soil_soc_g_kg": 20.0,
                    "soil_clay_pct": 30.0,
                    "season_temperature_c": 12.0,
                    "season_precipitation_mm": rainfall,
                    "recent_yield_mean_t_ha": 5.0,
                }
            )
            yields.append(2.0 + rainfall / 100.0)

    return pd.DataFrame(rows, columns=SCENARIO_FEATURE_COLUMNS), np.array(yields)


@pytest.fixture
def fitted_model(training_data):
    features, yields = training_data
    model = create_model(
        n_estimators=20,
        learning_rate=0.3,
        max_depth=2,
        subsample=1.0,
        colsample_bytree=1.0,
    )
    model.set_params(model__n_jobs=1)
    return model.fit(features, yields)


def test_pipeline_learns_the_rainfall_signal_for_known_and_unseen_crops(
    fitted_model, training_data
):
    features, _ = training_data
    wheat = features.loc[features["crop"] == "wheat"].iloc[[0, -1]]
    maize = wheat.assign(crop="maize")
    prediction_data = pd.concat([wheat, maize], ignore_index=True)

    predictions = fitted_model.predict(prediction_data)

    assert predictions.shape == (4,)
    assert np.isfinite(predictions).all()
    assert predictions[0] < predictions[1]
    assert predictions[2] < predictions[3]


def test_saved_pipeline_preserves_predictions_after_loading(
    fitted_model, training_data, tmp_path
):
    features, _ = training_data
    prediction_data = pd.concat(
        [features, features.iloc[[0]].assign(crop="maize")],
        ignore_index=True,
    )
    expected = fitted_model.predict(prediction_data)
    model_path = tmp_path / "scenario_model.joblib"

    joblib.dump(fitted_model, model_path)
    restored_model = joblib.load(model_path)

    np.testing.assert_array_equal(restored_model.predict(prediction_data), expected)