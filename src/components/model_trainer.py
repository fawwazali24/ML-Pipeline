import json
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.components.model_evaluation import ModelEvaluation
from src.config import load_model_config
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class ModelTrainerConfig:
    model_file_path: str
    model_metadata_file_path: str


class Model_Trainer:
    def __init__(self, config=None):
        self.config = load_model_config() if config is None else config
        self.model_trainer_config = ModelTrainerConfig(
            model_file_path=self.config.get("model_path", "artifacts/model.pkl"),
            model_metadata_file_path=self.config.get("model_metadata_path", "artifacts/model_metadata.json"),
        )

    def _is_better(self, candidate_value, current_value, metric_name):
        if current_value is None:
            return True
        if metric_name in {"r2", "accuracy", "precision", "recall", "f1"}:
            return candidate_value > current_value
        return candidate_value < current_value

    def _get_scoring(self, task, metric):
        if task == "regression":
            score_map = {
                "r2": "r2",
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
            }
        else:
            score_map = {
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
            }
        return score_map.get(metric, score_map.get("r2" if task == "regression" else "accuracy"))

    def initiate_model_trainer(self, X_train, y_train, X_test, y_test):
        try:
            task = self.config.get("task", "regression")
            primary_metric = self.config.get("primary_metric", "r2")
            cv_folds = int(self.config.get("cv_folds", 5))
            random_state = int(self.config.get("random_seed", 42))

            models = {
                "Random Forest": RandomForestRegressor(random_state=random_state),
                "Decision Tree": DecisionTreeRegressor(random_state=random_state),
                "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
                "Linear Regression": LinearRegression(),
                "XGBRegressor": XGBRegressor(random_state=random_state, verbosity=0),
                "CatBoosting Regressor": CatBoostRegressor(verbose=False, random_seed=random_state),
                "AdaBoost Regressor": AdaBoostRegressor(random_state=random_state),
            }

            if task == "classification":
                models = {
                    "Random Forest": RandomForestRegressor(random_state=random_state),
                    "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
                    "Linear Regression": LinearRegression(),
                }

            best_model_name = None
            best_model = None
            best_score = None
            best_test_metrics = None
            best_cv_metrics = None

            for name, model in models.items():
                scoring = self._get_scoring(task, primary_metric)
                cv_metrics = ModelEvaluation.cross_validation_scores(model, X_train, y_train, cv_folds, scoring)
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                test_metrics = ModelEvaluation.compute_metrics(y_test, predictions, task)
                candidate_score = test_metrics[primary_metric]

                if self._is_better(candidate_score, best_score, primary_metric):
                    best_model_name = name
                    best_model = model
                    best_score = candidate_score
                    best_test_metrics = test_metrics
                    best_cv_metrics = cv_metrics

            if best_model is None:
                raise CustomException("No valid model was found for the configured task.", sys)

            logging.info(f"Best model found: {best_model_name} with {primary_metric}={best_score}")
            save_object(file_path=self.model_trainer_config.model_file_path, obj=best_model)

            metadata = {
                "task": task,
                "best_model_name": best_model_name,
                "primary_metric": primary_metric,
                "primary_metric_value": float(best_score),
                "cross_validation": best_cv_metrics,
                "test_metrics": best_test_metrics,
            }

            with open(self.model_trainer_config.model_metadata_file_path, "w", encoding="utf-8") as metadata_file:
                json.dump(metadata, metadata_file, indent=2)

            return metadata

        except Exception as e:
            raise CustomException(e, sys)

