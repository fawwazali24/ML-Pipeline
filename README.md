# Student Score Prediction Pipeline

This project implements a configurable tabular machine learning workflow for predicting student math scores using a modular pipeline design.

## Dataset and task

The bundled dataset is the student performance dataset in `notebook/data/stud.csv`. The default task is regression because `math_score` is continuous, and the default configuration is defined in `config/model_config.yaml`.

## Configuration

The project uses a centralized YAML config file for the pipeline settings:

- `source_path`
- `target_column`
- `feature_columns`
- `categorical_columns`
- `numeric_columns`
- `task`
- `primary_metric`
- `random_seed`
- `test_size`
- `cv_folds`
- `missing_value_threshold`
- `duplicate_policy`
- artifact paths for the preprocessor, model, and metadata

The loader is implemented in `src/config.py` and validates task/metric compatibility and relative paths before training begins.

## Pipeline stages

1. Ingestion reads the raw CSV and splits it into train/test files.
2. Validation checks required columns, duplicate rows, missingness, numeric coercion, and score range constraints.
3. Transformation fits a preprocessing pipeline using only the training data and saves the fitted preprocessor.
4. Training evaluates model candidates using cross-validation on the training split and then selects the best model on the configured primary metric.
5. Prediction loads the saved model and fitted preprocessor for inference.

## Usage

Run the full pipeline:

```bash
python -m src.pipeline.train_pipeline
```

Run the Flask app:

```bash
python app.py
```

## Artifacts

The training step writes the following files into `artifacts/`:

- `data.csv`
- `train.csv`
- `test.csv`
- `preprocessor.pkl`
- `model.pkl`
- `model_metadata.json`

## Validation

The validation layer raises `CustomException` when the configured rules fail. This includes missing required columns, duplicate rows, invalid numeric values, score range violations, and high missingness.

## Requirements

This project depends on `PyYAML` so the configuration file can be read safely at runtime.

