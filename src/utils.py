import os
import sys
import dill

import numpy as np
from sklearn.metrics import r2_score

from src.exception import customException
from src.logger import logging

def saveObject(filepath, obj):
    try:
        dir_path = os.path.dirname(filepath)
        os.makedirs(dir_path, exist_ok= True)

        with open(filepath, "wb") as f:
            dill.dump(obj, f)
    except Exception as e:
        raise customException(e, sys)


def evaluate(X_train, y_train, X_test, y_test, models):
    try:
        report = {}
        for i in range(len(list(models))):
            model = list(models.values())[i]
            model.fit(X_train, y_train)

            y_test_predict = model.predict(X_test)

            test_score = r2_score(y_test, y_test_predict)

            report[list(models.keys())[i]] = test_score

        return report

    except Exception as e:
        raise customException(e, sys)