import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ml.training.model_factory import create_model


def test_create_model_configures_default_regressor():
    pipeline = create_model()

    assert isinstance(pipeline, Pipeline)
    regressor = pipeline.named_steps["model"]
    assert isinstance(regressor, XGBRegressor)

    expected = {
        "objective": "reg:squarederror",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
    }
    parameters = regressor.get_params()
    assert {name: parameters[name] for name in expected} == expected


def test_create_model_passes_custom_parameters_to_regressor():
    custom = {
        "n_estimators": 25,
        "learning_rate": 0.12,
        "max_depth": 2,
        "subsample": 0.65,
        "colsample_bytree": 0.9,
        "min_child_weight": 3,
        "reg_lambda": 2.5,
    }

    regressor = create_model(**custom).named_steps["model"]

    parameters = regressor.get_params()
    assert {name: parameters[name] for name in custom} == custom


def test_preprocessor_encodes_known_crops_and_preserves_numeric_features():
    preprocessor = create_model().named_steps["preprocessor"]
    training_data = pd.DataFrame(
        {
            "crop": ["wheat", "barley"],
            "soil_ph": [6.4, 7.1],
            "season_precipitation_mm": [410.0, 325.0],
        }
    )
    prediction_data = pd.DataFrame(
        {
            "crop": ["barley", "wheat", "maize"],
            "soil_ph": [6.8, 6.2, 7.0],
            "season_precipitation_mm": [350.0, 425.0, 290.0],
        }
    )

    preprocessor.fit(training_data)
    transformed = preprocessor.transform(prediction_data)

    np.testing.assert_allclose(
        transformed,
        [
            [1.0, 0.0, 6.8, 350.0],
            [0.0, 1.0, 6.2, 425.0],
            [0.0, 0.0, 7.0, 290.0],
        ],
    )