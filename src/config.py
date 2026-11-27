from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "model_config.yaml"


def _resolve_relative_path(path_value: str | None) -> str | None:
    if path_value is None:
        return None
    if os.path.isabs(path_value):
        return path_value
    return str((PROJECT_ROOT / path_value).resolve())


def _validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("Model configuration must be a dictionary.")

    target_column = config.get("target_column")
    if not target_column:
        raise ValueError("Configuration must define a target column.")

    feature_columns = config.get("feature_columns", [])
    if target_column in feature_columns:
        raise ValueError("Target column cannot also appear in feature columns.")

    numeric_columns = config.get("numeric_columns", [])
    categorical_columns = config.get("categorical_columns", [])
    duplicate_feature_groupings = set(numeric_columns) & set(categorical_columns)
    if duplicate_feature_groupings:
        raise ValueError(
            f"Numeric and categorical columns overlap: {sorted(duplicate_feature_groupings)}"
        )

    task = str(config.get("task", "regression")).lower()
    if task not in {"regression", "classification"}:
        raise ValueError(f"Unsupported task '{task}'. Supported tasks: regression, classification.")

    primary_metric = str(config.get("primary_metric", "r2")).lower()
    regression_metrics = {"r2", "rmse", "mae"}
    classification_metrics = {"accuracy", "precision", "recall", "f1"}
    valid_metrics = regression_metrics | classification_metrics
    if primary_metric not in valid_metrics:
        raise ValueError(f"Unsupported primary metric '{primary_metric}'.")
    if task == "regression" and primary_metric not in regression_metrics:
        raise ValueError(f"Metric '{primary_metric}' is invalid for a regression task.")
    if task == "classification" and primary_metric not in classification_metrics:
        raise ValueError(f"Metric '{primary_metric}' is invalid for a classification task.")

    data_config_keys = ["source_path", "raw_data_path", "train_data_path", "test_data_path"]
    for key in data_config_keys:
        value = config.get(key)
        if value:
            config[key] = _resolve_relative_path(value)

    artifact_keys = ["preprocessor_path", "model_path", "model_metadata_path"]
    for key in artifact_keys:
        value = config.get(key)
        if value:
            config[key] = _resolve_relative_path(value)

    score_ranges = config.get("score_ranges", {})
    if target_column in score_ranges:
        target_range = score_ranges[target_column]
        if not isinstance(target_range, dict):
            raise ValueError(f"Score range for '{target_column}' must be a dictionary.")
        if "min" in target_range and "max" in target_range and target_range["min"] >= target_range["max"]:
            raise ValueError(f"Invalid score range for '{target_column}'.")

    feature_ranges = config.get("feature_ranges", {})
    if not isinstance(feature_ranges, dict):
        raise ValueError("Feature ranges must be a dictionary.")
    for column, feature_range in feature_ranges.items():
        if column not in feature_columns:
            raise ValueError(f"Feature range configured for non-feature column '{column}'.")
        if column not in numeric_columns:
            raise ValueError(f"Feature range can only be configured for numeric column '{column}'.")
        if not isinstance(feature_range, dict) or not feature_range:
            raise ValueError(f"Feature range for '{column}' must define min and/or max.")
        if set(feature_range) - {"min", "max"}:
            raise ValueError(f"Feature range for '{column}' may only define min and max.")
        for bound, value in feature_range.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Feature range '{bound}' for '{column}' must be numeric.")
        if (
            "min" in feature_range
            and "max" in feature_range
            and feature_range["min"] >= feature_range["max"]
        ):
            raise ValueError(f"Invalid feature range for '{column}'.")

    return config


def load_model_config(config_path: str | os.PathLike[str] | None = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    return _validate_config(config)
