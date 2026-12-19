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
    "K- Neighbors Regressor": KNeighborsRegressor(),
    "XGBRegressor": XGBRegressor(),
    "CatBoosting Regressor": CatBoostRegressor(verbose=False),
    "AdaBoost Regressor": AdaBoostRegressor(),
}
            params = {
    "Decision Tree": {
        "criterion": ["squared_error", "friedman_mse", "absolute_error"],
        #"max_depth": [None, 5, 10, 20],
        #"min_samples_split": [2, 5, 10]
    },
    "Random Forest": {
        "n_estimators": [8, 16, 32, 64, 128, 256],
        #"max_depth": [None, 10, 20],
        #"max_features": ["sqrt", 1.0]
    },
    "Gradient Boosting": {
        "learning_rate": [0.1, 0.05, 0.01],
        "subsample": [0.6, 0.7, 0.85, 1.0],
        "n_estimators": [8, 16, 32, 64, 128, 256],
        #"max_depth": [3, 5]
    },
    "Linear Regression": {},  # Pas d'hyperparamètres majeurs à régler sur LinearRegression standard
    "K- Neighbors Regressor": {
        "n_neighbors": [3, 5, 7, 9, 11],
        #"weights": ["uniform", "distance"],
        #"p": [1, 2]  # 1 = distance Manhattan, 2 = distance Euclidienne
    },
    "XGBRegressor": {
        "learning_rate": [0.1, 0.05, 0.01],
        "n_estimators": [64, 128, 256],
        #"max_depth": [3, 6, 9],
        #"subsample": [0.8, 1.0]
    },
    "CatBoosting Regressor": {
        "depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "iterations": [30, 50, 100]
    },
    "AdaBoost Regressor": {
        "learning_rate": [0.1, 0.05, 0.5, 1.0],
        "n_estimators": [32, 64, 128, 256],
        #"loss": ["linear", "square", "exponential"]
    }
}

            

            model_report:dict = evaluate(X_train = X_train, y_train = y_train, X_test = X_test, y_test = y_test, models = models, params= params)
            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[list(model_report.values()).index(best_model_score)]
            best_model = models[best_model_name]

            if best_model_score<0.6:
                raise customException("Pas de meilleur modèle trouvé")

            saveObject(
                filepath= self.model_trainer_config.model_trainer_path,
                obj = best_model
            )

            return best_model_score

        except Exception as e:
            raise customException(e, sys)
