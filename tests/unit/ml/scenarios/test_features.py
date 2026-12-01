import json

from ml.scenarios.features import SCENARIO_FEATURE_COLUMNS, TARGET_COLUMN
from ml.scenarios.scenario_service import MODEL_FILE


def test_prediction_columns_match_the_trained_model_in_order():
    metadata_path = MODEL_FILE.with_name("metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert SCENARIO_FEATURE_COLUMNS == metadata["feature_columns"]
    assert TARGET_COLUMN == metadata["target_column"]


def test_historical_yield_is_a_predictor_and_observed_yield_is_only_the_target():
    assert TARGET_COLUMN == "average_yield_t_ha"
    assert TARGET_COLUMN not in SCENARIO_FEATURE_COLUMNS
    assert SCENARIO_FEATURE_COLUMNS.count("recent_yield_mean_t_ha") == 1