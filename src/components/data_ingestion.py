import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.components.data_validation import DataValidation
from src.config import load_model_config
from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    source_path: str
    raw_data_path: str
    train_data_path: str
    test_data_path: str
    test_size: float
    random_seed: int


class DataIngestion:
    def __init__(self, config=None):
        self.config = load_model_config() if config is None else config
        self.ingestion_config = DataIngestionConfig(
            source_path=self.config["source_path"],
            raw_data_path=self.config["raw_data_path"],
            train_data_path=self.config["train_data_path"],
            test_data_path=self.config["test_data_path"],
            test_size=float(self.config.get("test_size", 0.2)),
            random_seed=int(self.config.get("random_seed", 42)),
        )

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method of component")
        try:
            df = pd.read_csv(self.ingestion_config.source_path)
            logging.info("Read the dataset as dataframe")

            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info("Train test split initiated")
            train_set, test_set = train_test_split(
                df,
                test_size=self.ingestion_config.test_size,
                random_state=self.ingestion_config.random_seed,
            )

            validator = DataValidation(self.config)
            train_set = validator.validate(train_set, stage_name="train")
            test_set = validator.validate(test_set, stage_name="test")

            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)
            logging.info("Ingestion of the data is completed.")

            return self.ingestion_config.train_data_path, self.ingestion_config.test_data_path

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    obj = DataIngestion()
    obj.initiate_data_ingestion()


