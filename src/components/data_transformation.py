import sys
import os
from dataclasses import dataclass

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np

from src.exception import customException
from src.logger import logging
from src.utils import saveObject

@dataclass
class DataTransformationConfig:
    preprocessor_obj_filepath = os.path.join("data", "preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformation(self):
        try:
            numerical_features = ["writing_score", "reading_score"]
            categorical_features = [
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course",
            ]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy = "median")),
                    ("scaler", StandardScaler())
                ]
            )
            categorical_pipeline = Pipeline(
                steps = [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehotencoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            )

            processor = ColumnTransformer(
                [
                    ("numerical_pipeline", num_pipeline, numerical_features),
                    ("categorical_pipeline", categorical_pipeline, categorical_features)
                ]
            )

            return processor 
        
        except Exception as e:
            raise customException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            preprocessing_obj = self.get_data_transformation()
            target_column_name = 'math_score'

            input_feature_train_df = train_df.drop(columns = [target_column_name])
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns = [target_column_name])
            target_feature_test_df = test_df[target_column_name]

            input_features_train_array = preprocessing_obj.fit_transform(input_feature_train_df)
            input_features_test_array = preprocessing_obj.transform(input_feature_test_df)

            train_array = np.c_[
                input_features_train_array,
                np.array(target_feature_train_df)
            ]
            test_array = np.c_[
                            input_features_test_array,
                            np.array(target_feature_test_df)
                        ]

            saveObject(
                filepath = self.data_transformation_config.preprocessor_obj_filepath, 
                obj = preprocessing_obj
            )

            return(
                train_array,
                test_array,
                self.data_transformation_config.preprocessor_obj_filepath
            )
        except Exception as e:
            raise customException(e, sys)
