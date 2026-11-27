import sys

import pandas as pd

from src.components.data_validation import DataValidation
from src.config import load_model_config
from src.exception import CustomException
from src.utils import load_object


class PredictPipeline:
    def __init__(self):
        self.config = load_model_config()

    def predict(self, features):
        try:
            model = load_object(file_path=self.config["model_path"])
            preprocessor = load_object(file_path=self.config["preprocessor_path"])
            feature_columns = list(self.config["feature_columns"])
            feature_data = DataValidation(self.config).validate_feature_ranges(features[feature_columns])
            data_scaled = preprocessor.transform(feature_data)
            preds = model.predict(data_scaled)
            return preds
        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    def __init__(
        self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education,
        lunch: str,
        test_preparation_course: str,
        reading_score: int,
        writing_score: int,
    ):
        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch = lunch
        self.test_preparation_course = test_preparation_course
        self.reading_score = reading_score
        self.writing_score = writing_score

    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "gender": [self.gender],
                "race_ethnicity": [self.race_ethnicity],
                "parental_level_of_education": [self.parental_level_of_education],
                "lunch": [self.lunch],
                "test_preparation_course": [self.test_preparation_course],
                "reading_score": [self.reading_score],
                "writing_score": [self.writing_score],
            }
            return pd.DataFrame(custom_data_input_dict)
        except Exception as e:
            raise CustomException(e, sys)
