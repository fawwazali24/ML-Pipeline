import logging
import sys

import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.data_validation import DataValidation
from src.components.model_trainer import Model_Trainer
from src.config import load_model_config
from src.exception import CustomException


def train_pipeline():
    try:
        config = load_model_config()
        logging.info("Starting training pipeline")

        ingestion = DataIngestion(config)
        train_path, test_path = ingestion.initiate_data_ingestion()

        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        validator = DataValidation(config)
        train_df = validator.validate(train_df, stage_name="train")
        test_df = validator.validate(test_df, stage_name="test")

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        transformation = DataTransformation(config)
        X_train, y_train, X_test, y_test, _ = transformation.initiate_data_transformation(train_path, test_path)

        trainer = Model_Trainer(config)
        result = trainer.initiate_model_trainer(X_train, y_train, X_test, y_test)

        logging.info("Training pipeline completed successfully")
        return result

    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    print(train_pipeline())
