from src.config import load_model_config
from src.pipeline.train_pipeline import train_pipeline


def test_model_config_is_valid():
    config = load_model_config()
    assert config["task"] == "regression"
    assert config["target_column"] == "math_score"
    assert "math_score" not in config["feature_columns"]
    assert config["feature_ranges"]["reading_score"] == {"min": 0, "max": 100}
    assert config["feature_ranges"]["writing_score"] == {"min": 0, "max": 100}


def test_training_pipeline_runs():
    result = train_pipeline()
    assert result["task"] == "regression"
    assert "best_model_name" in result
