import os
import sys
import dill

import numpy as np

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