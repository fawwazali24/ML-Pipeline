import logging
from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score
from sklearn.model_selection import cross_val_score


class ModelEvaluation:
    @staticmethod
    def compute_regression_metrics(y_true, y_pred):
        return {
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    @staticmethod
    def compute_classification_metrics(y_true, y_pred):
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }

    @staticmethod
    def compute_metrics(y_true, y_pred, task: str):
        if task == "regression":
            return ModelEvaluation.compute_regression_metrics(y_true, y_pred)
        return ModelEvaluation.compute_classification_metrics(y_true, y_pred)

    @staticmethod
    def cross_validation_scores(model, X, y, cv_folds: int, scoring: str):
        scores = cross_val_score(model, X, y, cv=cv_folds, scoring=scoring)
        return {
            "cv_mean": float(scores.mean()),
            "cv_std": float(scores.std()),
        }

    @staticmethod
    def metric_direction(metric: str):
        return "maximize" if metric in {"r2", "accuracy", "precision", "recall", "f1"} else "minimize"

    @staticmethod
    def primary_metric_score(metrics: Dict[str, float], primary_metric: str):
        return metrics[primary_metric]
