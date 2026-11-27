import pandas as pd
import pytest

from src.components.data_validation import DataValidation
from src.exception import CustomException


@pytest.fixture
def config():
    return {
        "target_column": "math_score",
        "feature_columns": ["reading_score"],
        "numeric_columns": ["reading_score"],
        "categorical_columns": [],
        "feature_ranges": {"reading_score": {"min": 0, "max": 100}},
        "score_ranges": {"math_score": {"min": 0, "max": 100}},
        "missing_value_threshold": 0.2,
    }


def test_feature_range_includes_boundaries(config):
    validator = DataValidation(config)
    df = pd.DataFrame({"reading_score": [0, 100]})

    validated = validator.validate_feature_ranges(df)

    assert validated["reading_score"].tolist() == [0, 100]


@pytest.mark.parametrize("value", [-1, 101])
def test_training_validation_rejects_out_of_range_feature(config, value):
    validator = DataValidation(config)
    df = pd.DataFrame({"reading_score": [value], "math_score": [50]})

    with pytest.raises(CustomException, match="Values"):
        validator.validate(df)


def test_feature_range_rejects_non_numeric_prediction_input(config):
    validator = DataValidation(config)
    df = pd.DataFrame({"reading_score": ["unknown"]})

    with pytest.raises(CustomException, match="Non-numeric"):
        validator.validate_feature_ranges(df)
