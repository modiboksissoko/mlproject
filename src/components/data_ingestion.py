import os
import sys

from src.logger import logging
from src.exception import customException

from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

import pandas as pd
from sklearn.model_selection import train_test_split

from dataclasses import dataclass

@dataclass
class DataIngestionConfig:
    train_path:str = os.path.join("data", "train.csv")
    test_path:str = os.path.join("data", "test.csv")
    raw_path:str = os.path.join("data", "raw.csv")

class DataIngestion:
    def __init__(self):
        self.data_config = DataIngestionConfig()

    def initiate_data_ingestion(self):

        try:
            logging.info("Dans la méthode d'initialisation de data ingestion")
            os.makedirs(os.path.dirname(self.data_config.train_path), exist_ok= True)
            logging.info("Repertoire data creé avec succès - Récuperation des données brutes sous forme de dataFrame")
            df = pd.read_csv(r"notebook\data\stud.csv")
            logging.info("Récupération des donnés brutes avec succès - Séparation du train set et test set")
            train_set, test_set = train_test_split(df, test_size = 0.2, random_state= 42)
            logging.info("Train et Test splitting avec succès - Sauvegarde des fichiers")
            train_set.to_csv(self.data_config.train_path, index = False, header= True)
            test_set.to_csv(self.data_config.test_path, index = False, header= True)
            df.to_csv(self.data_config.raw_path, index = False, header= True)

            return(
                self.data_config.train_path,
                self.data_config.test_path
            )
        except Exception as e:
            raise customException(e, sys)

if __name__ == "__main__":
    data_ingestion = DataIngestion()
    train_path, test_path = data_ingestion.initiate_data_ingestion()
    data_transformation = DataTransformation()
    train_array, test_array = data_transformation.initiate_data_transformation(train_path= train_path, test_path= test_path)
    model_trainer = ModelTrainer()
    score = model_trainer.initiate_model_trainer(train_array=train_array, test_array=test_array)

    print(f"Le score est {score}")
