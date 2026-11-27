import logging
import sys
from typing import Dict, Iterable

import pandas as pd

from src.config import load_model_config
from src.exception import CustomException


class DataValidation:
    def __init__(self, config=None):
        self.config = load_model_config() if config is None else config
        self.required_columns = list(self.config.get("feature_columns", [])) + [self.config.get("target_column")]

    def _report_missingness(self, df: pd.DataFrame) -> Dict[str, float]:
        return {
            column: round(float(df[column].isna().mean() * 100), 2)
            for column in self.required_columns
            if column in df.columns
        }

    def validate_feature_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            validated_df = df.copy()
            for column, feature_range in self.config.get("feature_ranges", {}).items():
                if column not in validated_df.columns:
                    raise ValueError(f"Missing ranged feature column '{column}'.")

                numeric_values = pd.to_numeric(validated_df[column], errors="coerce")
                invalid_values = validated_df[column].notna() & numeric_values.isna()
                if invalid_values.any():
                    raise ValueError(f"Non-numeric value detected in ranged feature column '{column}'.")

                min_value = feature_range.get("min")
                max_value = feature_range.get("max")
                if min_value is not None and (numeric_values < min_value).any():
                    raise ValueError(f"Values below {min_value} detected in feature column '{column}'.")
                if max_value is not None and (numeric_values > max_value).any():
                    raise ValueError(f"Values above {max_value} detected in feature column '{column}'.")
                validated_df[column] = numeric_values

            return validated_df
        except Exception as exc:
            if isinstance(exc, CustomException):
                raise
            raise CustomException(exc, sys)

    def validate(self, df: pd.DataFrame, stage_name: str = "dataset") -> pd.DataFrame:
        try:
            target_column = self.config.get("target_column")
            feature_columns = list(self.config.get("feature_columns", []))
            required_columns = feature_columns + [target_column]
            missing_columns = [column for column in required_columns if column not in df.columns]
            if missing_columns:
                raise CustomException(f"Missing required columns: {missing_columns}", sys)

            duplicate_policy = self.config.get("duplicate_policy", "drop")
            if df.duplicated(subset=required_columns).any():
                if duplicate_policy == "error":
                    raise CustomException("Duplicate rows detected in the data.", sys)
                df = df.drop_duplicates(subset=required_columns).reset_index(drop=True)
                logging.info(f"[{stage_name}] Duplicate rows removed: {df.shape[0]} rows remain.")

            threshold = float(self.config.get("missing_value_threshold", 0.2))
            missingness = self._report_missingness(df)
            for column, percent_missing in missingness.items():
                if percent_missing > threshold * 100:
                    raise CustomException(
                        f"Column '{column}' is missing {percent_missing}% of values, exceeding the configured threshold of {threshold * 100}%.",
                        sys,
                    )

            numeric_columns = list(self.config.get("numeric_columns", []))
            for column in numeric_columns:
                if column not in df.columns:
                    continue
                coerced = pd.to_numeric(df[column], errors="coerce")
                if coerced.isna().any():
                    raise CustomException(f"Non-numeric value detected in numeric column '{column}'.", sys)
                df[column] = coerced

            df = self.validate_feature_ranges(df)

            score_range = self.config.get("score_ranges", {}).get(target_column, {})
            if score_range:
                min_value = score_range.get("min")
                max_value = score_range.get("max")
                if min_value is not None and (df[target_column] < min_value).any():
                    raise CustomException(f"Values below {min_value} detected in target column '{target_column}'.", sys)
                if max_value is not None and (df[target_column] > max_value).any():
                    raise CustomException(f"Values above {max_value} detected in target column '{target_column}'.", sys)

            logging.info(f"[{stage_name}] Validation passed. Missingness: {missingness}")
            return df
        except Exception as exc:
            if isinstance(exc, CustomException):
                raise
            raise CustomException(exc, sys)
