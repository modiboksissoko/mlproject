import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)

from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import r2_score


from src.logger import logging
from src.exception import customException

from src.utils import saveObject, evaluate



@dataclass
class ModelTrainerConfig:
    model_trainer_path = os.path.join("data", "model.pkl")

class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            X_train, y_train, X_test, y_test = (
                train_array[:,:-1],
                train_array[:,-1],
                test_array[:,:-1],
                test_array[:,-1]
            )

            models = {
                "Random Forest": RandomForestRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "Linear Regression": LinearRegression(),
                "K- Neighbors Classifier": KNeighborsRegressor(),
                "XGBClassifier": XGBRegressor(),
                "CatBoostingClassifier": CatBoostRegressor(),
                "AdaBoost Classifier": AdaBoostRegressor()
            }

            model_report:dict = evaluate(X_train = X_train, y_train = y_train, X_test = X_test, y_test = y_test, models = models)
            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[list(model_report.values()).index(best_model_score)]
            best_model = models[best_model_name]

            if best_model_score<0.6:
                raise customException("Pas de meilleur modèle trouvé")

            saveObject(
                filepath= self.model_trainer_config.model_trainer_path,
                obj= best_model
            )

            return best_model_score

        except Exception as e:
            raise customException(e, sys)
