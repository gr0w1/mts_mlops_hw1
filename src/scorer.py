"""
Этап 3 пайплайна: скоринг (инференс модели).
Модель CatBoost загружается из ./models/my_catboost.cbm.
Inference только на CPU (GPU отключена через переменную окружения).
"""
import os

import pandas as pd
from catboost import CatBoostClassifier

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/my_catboost.cbm")
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))

model = CatBoostClassifier()
model.load_model(MODEL_PATH)

def make_pred(processed_df: pd.DataFrame):
    """
    Возвращает (submission_df, y_proba).
    Модель сама отбирает нужные ей 20 признаков по именам колонок.
    """
    features = processed_df[model.feature_names_]
    y_proba = model.predict_proba(features)[:, 1]

    submission = pd.DataFrame({
        "score": y_proba,
        "fraud_flag": (y_proba > THRESHOLD).astype(int),
    })
    return submission, y_proba
