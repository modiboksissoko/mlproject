from src.exception import customException
from src.logger import logging

import os
import sys

import pandas as pd
import numpy as np

from src.utils import load

class CustomData:
    def __init__(
        self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education: str,
        lunch: str,
        test_preparation_course: str,
        reading_score: int,
        writing_score: int
    ):
        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch = lunch
        self.test_preparation_course = test_preparation_course
        self.reading_score = int(reading_score)
        self.writing_score = int(writing_score)

    def get_data_as_data_frame(self):
        try:
            custom_data_input = {
                "gender": [self.gender],
                "race_ethnicity": [self.race_ethnicity],
                "parental_level_of_education": [self.parental_level_of_education],
                "lunch": [self.lunch],
                "test_preparation_course": [self.test_preparation_course],
                "reading_score": [self.reading_score],
                "writing_score": [self.writing_score],
            }

            return pd.DataFrame(custom_data_input)
        except Exception as e:
            raise customException(e, sys)          
class PredictPipeline:
    
    def __init__(self):
        pass
    
    def get_prediction(self, features):
        try:
            model_path = r"data\model.pkl"
            preprocessor_path = r"data\preprocessor.pkl"
            
            model = load(model_path)
            preprocessor = load(preprocessor_path)
            
            input_features_transformed = preprocessor.transform(features)
            
            math_score = model.predict(input_features_transformed)
            
            return math_score
        except Exception as e:
            raise customException(e, sys)
        
        