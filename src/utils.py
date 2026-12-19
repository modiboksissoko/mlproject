import os
import sys
import dill

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV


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


def evaluate(X_train, y_train, X_test, y_test, models, params):
    try:
        os.environ["LOKY_MAX_CPU_COUNT"] = "4"
        report = {}
        for i in range(len(list(models))):
            model_name = list(models.keys())[i]
            model = list(models.values())[i]
            para = params[model_name]

            gs = GridSearchCV(model, para, cv=3)
            gs.fit(X_train, y_train)

            model.set_params(**gs.best_params_)
            model.fit(X_train, y_train)

            y_test_predict = model.predict(X_test)

            test_score = r2_score(y_test, y_test_predict)

            report[model_name] = test_score

        return report

    except Exception as e:
        raise customException(e, sys)

def load(filepath):
    try:
        with open(filepath, "rb") as fileObject:
            return dill.load(fileObject)
    except Exception as e:
        raise customException(e, sys)